"""Smart order routing as a finite-horizon Markov Decision Process (objective 1).

State   : time and inventory remaining, schedule deviation, spread, price moves since
          arrival, realized volatility, per-venue imbalance and depth, depth depletion,
          online estimates of dark-pool fill rates and markouts, a regime-stress score
          and order characteristics. 26 features, all normalised.
Action  : factorised MultiDiscrete (size, route, style)
          size  - multiple of the "neutral" rate (remaining shares / steps left)
          route - NYSE, NASDAQ, CBOE, DARK_A, DARK_B, or SPLIT across lit venues
          style - passive (post / rest at mid) or aggressive (take / ping-then-sweep)
Reward  : minus the per-step increment of implementation shortfall in basis points
          of arrival notional. The increments sum exactly to the episode IS:
              r_t = -[ side*(p_t - S_t)*q_t + fees_t + side*(S_{t+1} - S_t)*R_{t+1} ] / (S_0 X)
          plus an opportunity-cost penalty on shares left unfilled at the horizon.
The last decision step is forced to complete the order by sweeping lit venues.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from rlsor.config import DEFAULT_VENUES, REGIMES, Config, VenueSpec
from rlsor.env.regime_detector import RegimeDetector
from rlsor.market.calendar import Scenario, ScenarioSampler
from rlsor.market.simulator import SPLIT_LIT, MarketSimulator

OBS_DIM = 26


@dataclass
class EpisodeLog:
    """Accumulates everything needed for metrics and cost decomposition ($)."""
    spread_cost: float = 0.0
    fees: float = 0.0
    timing_exog: float = 0.0
    impact_transient: float = 0.0
    impact_permanent: float = 0.0
    strategic: float = 0.0
    adverse_info: float = 0.0
    dark_adverse: float = 0.0
    opportunity: float = 0.0
    exec_notional: float = 0.0
    executed: float = 0.0
    aggressive: float = 0.0
    passive: float = 0.0
    dark: float = 0.0
    venue_fills: Dict[str, float] = field(default_factory=dict)
    path: list = field(default_factory=list)


class ExecutionEnv:
    def __init__(self, cfg: Config, sampler: Optional[ScenarioSampler] = None,
                 venues: Sequence[VenueSpec] = DEFAULT_VENUES, seed: int = 0):
        self.cfg = cfg
        self.sampler = sampler
        self.venues = list(venues)
        self.n_lit = sum(v.kind == "lit" for v in self.venues)
        self.n_dark = sum(v.kind == "dark" for v in self.venues)
        self.route_names = [v.name for v in self.venues] + ["SPLIT_LIT"]
        self.size_mults = np.asarray(cfg.task.size_multipliers, dtype=float)
        self.action_dims = (len(self.size_mults), len(self.route_names), 2)
        self.obs_dim = OBS_DIM
        self.rng = np.random.default_rng(seed)
        self.n_steps = cfg.task.n_steps

    # ------------------------------------------------------------------
    def reset(self, scenario: Optional[Scenario] = None) -> np.ndarray:
        if scenario is None:
            scenario = self.sampler.sample(self.rng)
        self.sc = scenario
        self.sim = MarketSimulator(self.cfg.market, scenario, self.n_steps, self.venues)
        self.side = scenario.side
        self.X = scenario.pct_adv * self.cfg.market.adv
        self.R = self.X
        self.S0 = self.sim.mid
        self.notional0 = self.S0 * self.X
        self.t = 0
        self.log = EpisodeLog()
        ref_vol = REGIMES["normal"].daily_vol * math.sqrt(self.sim.dt / self.cfg.market.session_minutes)
        self.detector = RegimeDetector(ref_vol, REGIMES["normal"].spread_ticks)
        self.last_ret = 0.0
        self.last_fill_ratio = 1.0
        self.last_volume_ratio = 1.0
        # Online Beta posteriors for dark-pool fill rates and EWMA markouts.
        self.dark_alpha = np.ones(self.n_dark)
        self.dark_beta = np.ones(self.n_dark)
        self.dark_markout = np.zeros(self.n_dark)
        self.cum_cost = 0.0
        return self._obs()

    # ------------------------------------------------------------------
    def neutral_qty(self) -> float:
        return self.R / max(1, self.n_steps - self.t)

    def decode(self, action: Sequence[int]) -> Tuple[float, int, int]:
        size_idx, route_idx, style = (int(a) for a in action)
        qty = min(self.R, self.size_mults[size_idx] * self.neutral_qty())
        route = SPLIT_LIT if route_idx == len(self.route_names) - 1 else route_idx
        return qty, route, style

    def step(self, action: Sequence[int]):
        return self.step_order(*self.decode(action))

    def step_order(self, qty: float, route: int, style: int):
        """Execute an explicit child order (used by baselines and by `step`)."""
        last = self.t == self.n_steps - 1
        qty = float(min(max(qty, 0.0), self.R))
        if last:
            qty = self.R
        sim, side, S_t = self.sim, self.side, self.sim.mid
        R_before = self.R
        res = sim.step(qty, route, style, force_complete=last)
        filled = min(res.filled, self.R)
        self.R -= filled
        if self.R < 1e-6:
            self.R = 0.0
        S_next = res.mid_after

        # Cost accounting ($) -------------------------------------------------
        lg = self.log
        lg.spread_cost += res.cost_vs_mid
        lg.fees += res.fees
        dS = S_next - S_t
        comps = {"timing_exog": res.d_exog, "impact_transient": res.d_transient,
                 "impact_permanent": res.d_permanent, "strategic": res.d_strategic,
                 "adverse_info": res.d_adverse}
        # Linear split of the price move; the convexity residual goes to timing.
        linear = 0.0
        for name, d in comps.items():
            part = side * S_t * d * self.R
            linear += part
            setattr(lg, name, getattr(lg, name) + part)
        lg.timing_exog += side * dS * self.R - linear
        lg.dark_adverse += res.adverse_cost
        lg.exec_notional += res.cost_vs_mid * side + S_t * filled  # sum of price*qty
        lg.executed += filled
        lg.aggressive += res.aggressive
        lg.passive += res.passive
        lg.dark += res.dark
        for k, v in res.venue_fills.items():
            lg.venue_fills[k] = lg.venue_fills.get(k, 0.0) + v

        step_cost = res.cost_vs_mid + res.fees + side * dS * self.R
        penalty = 0.0
        if last and self.R > 0:
            penalty = self.cfg.task.unfilled_penalty_bps * 1e-4 * self.S0 * self.R
            lg.opportunity += penalty
        reward = -(step_cost + penalty) / self.notional0 * 1e4
        if self.cfg.task.risk_aversion > 0:
            risk = (sim.step_vol * self.R / self.X * 1e4) ** 2
            reward -= self.cfg.task.risk_aversion * risk
        self.cum_cost += (step_cost + penalty) / self.notional0 * 1e4
        lg.path.append((self.t, qty, filled, route, style, S_t))

        # Feature bookkeeping --------------------------------------------------
        self.last_ret = math.log(S_next / S_t)
        self.detector.update(self.last_ret, sim.spread_ticks)
        self.last_fill_ratio = filled / qty if qty > 0 else 1.0
        self.last_volume_ratio = res.market_volume / max(sim.expected_step_volume(self.t), 1.0)
        if self.n_lit <= route < self.n_lit + self.n_dark and qty > 0:
            j = route - self.n_lit
            got = res.dark > 0
            self.dark_alpha[j] += got
            self.dark_beta[j] += 1 - got
            if got:
                m = res.dark_markouts.get(self.venues[route].name, 0.0)
                self.dark_markout[j] = 0.7 * self.dark_markout[j] + 0.3 * m

        self.t += 1
        done = self.t >= self.n_steps or self.R <= 0
        # Control variate for training only: the unpredictable exogenous price noise
        # times the pre-trade inventory has zero mean under any policy, so adding it
        # to the reward leaves expected returns unchanged but removes most variance.
        info = {"noise_cv": side * S_t * res.d_noise * R_before / self.notional0 * 1e4}
        if done:
            info["summary"] = self.summary()
        return self._obs(), float(reward), done, info

    # ------------------------------------------------------------------
    def _obs(self) -> np.ndarray:
        sim = self.sim
        snap = sim.snapshot()
        steps_left = max(1, self.n_steps - self.t)
        time_frac = steps_left / self.n_steps
        inv_frac = self.R / self.X
        neutral = max(self.neutral_qty(), 1.0)
        exp_vol_left = sum(sim.expected_step_volume(k) for k in range(self.t, self.n_steps))
        need = self.R / max(exp_vol_left, 1.0)
        ret_arrival = self.side * math.log(sim.mid / self.S0)
        o = np.empty(OBS_DIM, dtype=np.float32)
        o[0] = time_frac
        o[1] = inv_frac
        o[2] = inv_frac - time_frac
        o[3] = math.log(need + 1e-3) / 3.0
        o[4] = snap.spread_ticks / 5.0
        o[5] = np.clip(ret_arrival / (self.detector.ref_vol * math.sqrt(self.n_steps)), -5, 5)
        o[6] = np.clip(self.side * self.last_ret / self.detector.ref_vol, -5, 5)
        o[7] = math.log(self.detector.vol_ratio + 1e-3)
        o[8:11] = snap.imbalance_obs
        o[11:14] = np.log(snap.take_depth / neutral + 1e-3) / 3.0
        o[14:17] = np.log(snap.join_depth / neutral + 1e-3) / 3.0
        o[17:19] = self.dark_alpha / (self.dark_alpha + self.dark_beta)
        o[19:21] = np.clip(self.dark_markout / 10.0, -3, 3)
        o[21] = math.log(self.last_volume_ratio + 1e-3)
        o[22] = self.detector.score
        o[23] = float(np.mean(snap.depletion))
        o[24] = self.sc.pct_adv * 5.0
        o[25] = math.log(self.sc.horizon) / math.log(240.0)
        return o

    def summary(self) -> Dict[str, float]:
        lg, n0 = self.log, self.notional0
        bps = lambda x: x / n0 * 1e4  # noqa: E731
        total = (lg.spread_cost + lg.fees + lg.timing_exog + lg.impact_transient
                 + lg.impact_permanent + lg.strategic + lg.adverse_info + lg.opportunity)
        avg_px = lg.exec_notional / lg.executed if lg.executed > 0 else self.S0
        vwap = self.sim.market_vwap
        out = {
            "is_bps": bps(total),
            "spread_bps": bps(lg.spread_cost),
            "fees_bps": bps(lg.fees),
            "timing_bps": bps(lg.timing_exog),
            "transient_bps": bps(lg.impact_transient),
            "permanent_bps": bps(lg.impact_permanent),
            "strategic_bps": bps(lg.strategic),
            "info_bps": bps(lg.adverse_info),
            "dark_adverse_bps": bps(lg.dark_adverse),
            "opportunity_bps": bps(lg.opportunity),
            "vwap_slippage_bps": self.side * (avg_px - vwap) / vwap * 1e4 if lg.executed > 0 else 0.0,
            "fill_rate": lg.executed / self.X,
            "passive_frac": lg.passive / max(lg.executed, 1e-9),
            "dark_frac": lg.dark / max(lg.executed, 1e-9),
            "aggressive_frac": lg.aggressive / max(lg.executed, 1e-9),
            "pct_adv": self.sc.pct_adv,
            "horizon": self.sc.horizon,
            "regime": self.sc.regime_name,
            "date": str(self.sc.date.date()),
            "side": self.side,
        }
        for v in self.venues:
            out[f"venue_{v.name}"] = lg.venue_fills.get(v.name, 0.0) / max(lg.executed, 1e-9)
        return out
