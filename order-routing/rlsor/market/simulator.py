"""Multi-venue limit-order-book market simulator.

A mesoscopic model: time advances in decision steps (seconds to minutes) and each
step aggregates the order flow of that interval. It reproduces the effects the
proposal identifies as missing from price-taker simulators:

* a consolidated NBBO with venue-specific depth, fees and latency (3 lit venues);
* a latent order-book imbalance that predicts short-term returns (Cont et al. 2010);
* self-exciting order flow (discrete Hawkes, Bacry et al. 2015) and price jumps;
* book walking, depth depletion and resilience (temporary impact);
* transient (propagator) and square-root permanent impact (Almgren et al. 2005);
* other participants detecting the agent's participation and trading ahead of it;
* latency-driven quote fading, worse when spraying venues with different latencies;
* dark midpoint pools with uncertain fills and adverse selection;
* intra-episode regime switches.

All exogenous randomness for a scenario is drawn up front from the scenario seed,
so different strategies run on the same scenario see the same market noise
(common random numbers). This makes paired comparisons far more powerful.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Sequence

import numpy as np

from rlsor.config import DEFAULT_VENUES, REGIMES, MarketConfig, RegimeParams, VenueSpec
from rlsor.market.calendar import Scenario, intraday_profile

PASSIVE, AGGRESSIVE = 0, 1
SPLIT_LIT = -1  # route code for "spread across all lit venues"

_SWITCH_ORDER = ["calm", "normal", "volatile", "stressed"]


@dataclass
class BookSnapshot:
    spread_ticks: int
    take_depth: np.ndarray      # touch depth on the side the agent would take, per lit venue
    join_depth: np.ndarray      # queue on the side the agent would join, per lit venue
    imbalance_obs: np.ndarray   # noisy imbalance seen at each lit venue (signed for the agent)
    depletion: np.ndarray       # fraction of venue depth currently depleted by the agent


@dataclass
class StepResult:
    filled: float = 0.0
    cost_vs_mid: float = 0.0       # sum side*(price - decision mid)*qty  ($)
    fees: float = 0.0              # $
    aggressive: float = 0.0
    passive: float = 0.0
    dark: float = 0.0
    venue_fills: Dict[str, float] = field(default_factory=dict)
    mid_before: float = 0.0
    mid_after: float = 0.0
    # log-price change components (side-signed later by the env)
    d_exog: float = 0.0
    d_transient: float = 0.0
    d_permanent: float = 0.0
    d_strategic: float = 0.0
    d_adverse: float = 0.0
    market_volume: float = 0.0
    dark_markouts: Dict[str, float] = field(default_factory=dict)
    adverse_cost: float = 0.0       # $ lost on dark fills against informed flow
    d_noise: float = 0.0            # unpredictable exogenous part of the log move


class MarketSimulator:
    N_EXO = 12

    def __init__(self, cfg: MarketConfig, scenario: Scenario, n_steps: int,
                 venues: Sequence[VenueSpec] = DEFAULT_VENUES):
        self.cfg = cfg
        self.sc = scenario
        self.side = scenario.side
        self.n_steps = n_steps
        self.venues = list(venues)
        self.lit = [v for v in self.venues if v.kind == "lit"]
        self.dark = [v for v in self.venues if v.kind == "dark"]
        self.n_lit, self.n_dark = len(self.lit), len(self.dark)
        self.dt = scenario.horizon / n_steps
        self.regime: RegimeParams = scenario.regime

        rng = np.random.default_rng(scenario.seed)
        self.exo = rng.standard_normal((n_steps + 1, self.N_EXO + 2 * self.n_lit))
        self.uni = rng.random((n_steps + 1, 4 + self.n_lit + 3 * self.n_dark))

        lit_vol = np.array([v.volume_share for v in self.lit])
        self.lit_vol_share = lit_vol / lit_vol.sum()
        lit_dep = np.array([v.depth_share for v in self.lit])
        self.lit_depth_share = lit_dep / lit_dep.sum()
        dk = np.array([v.volume_share for v in self.dark])
        self.dark_vol_share = dk / dk.sum()
        self.lit_latency = np.array([v.latency_ms for v in self.lit])

        # State ----------------------------------------------------------
        self.t = 0
        self.x = math.log(cfg.price0)   # exogenous log price
        self.J = 0.0                    # transient impact (log)
        self.P = 0.0                    # permanent impact (log)
        self.D = 0.0                    # strategic front-running drift (log)
        self.A = 0.0                    # adverse-selection shocks (log)
        self.I = 0.5 * float(self.exo[0, 1])   # latent imbalance (+ = buy pressure)
        self.excite = 1.0
        self.last_mult = 1.0
        self.detector = 0.0
        self.q_eff = 0.0                # information-weighted executed shares
        self.depleted = np.zeros(self.n_lit)
        self.vwap_num = 0.0
        self.vwap_den = 0.0
        self._pending_adverse = 0.0
        self.mid0 = self.mid
        self._prepare_step()

    # ------------------------------------------------------------------
    @property
    def mid(self) -> float:
        return math.exp(self.x + self.J + self.P + self.D + self.A)

    @property
    def step_vol(self) -> float:
        return self.regime.daily_vol * math.sqrt(self.dt / self.cfg.session_minutes)

    def expected_step_volume(self, t: int | None = None) -> float:
        t = self.t if t is None else t
        frac = self.sc.start_frac + (t + 0.5) * self.dt / self.cfg.session_minutes
        return (self.cfg.adv * self.dt / self.cfg.session_minutes
                * float(intraday_profile(min(frac, 1.0))) * self.regime.volume_mult)

    def _prepare_step(self) -> None:
        """Draw this step's traded volume and the visible book (exogenous)."""
        r, z = self.regime, self.exo[self.t]
        # Discrete Hawkes-style volume: excitation feeds on last step's activity.
        self.excite = 0.6 * self.excite + 0.4 * self.last_mult
        mult = ((1 - r.hawkes_branching) + r.hawkes_branching * self.excite) \
            * math.exp(0.3 * z[4] - 0.045)
        self.jump = self.uni[self.t, 0] < r.jump_prob
        if self.jump:
            mult *= 2.0
        self.vol_mult = mult
        self.volume = self.expected_step_volume() * mult
        spread = r.spread_ticks * math.exp(0.25 * z[5]) * (2.0 if self.jump else 1.0)
        self.spread_ticks = max(1, int(round(spread)))
        base = r.depth_frac * self.expected_step_volume()
        noise = np.exp(0.3 * z[self.N_EXO:self.N_EXO + self.n_lit] - 0.045)
        avail = np.clip(1.0 - self.depleted / (base * self.lit_depth_share * 4 + 1e-9), 0.2, 1.0)
        tilt = 0.4 * np.tanh(self.I) * self.side  # imbalance thins the side the agent takes
        venue_base = base * self.lit_depth_share * noise
        self.take_depth = venue_base * (1.0 - tilt) * avail
        self.join_depth = venue_base * (1.0 + tilt)
        imb_noise = 0.3 * z[self.N_EXO + self.n_lit:self.N_EXO + 2 * self.n_lit]
        self.imb_obs = np.clip(math.tanh(self.I) + imb_noise, -1.0, 1.0)

    def snapshot(self) -> BookSnapshot:
        base = self.regime.depth_frac * self.expected_step_volume() * self.lit_depth_share * 4
        return BookSnapshot(self.spread_ticks, self.take_depth.copy(), self.join_depth.copy(),
                            self.imb_obs * self.side, self.depleted / (base + 1e-9))

    # ------------------------------------------------------------------
    def _fade_probs(self, spray: bool) -> np.ndarray:
        r, cfg = self.regime, self.cfg
        hazard = cfg.fade_rate_per_ms * self.lit_latency * r.fade_mult
        if spray:
            gap = self.lit_latency - self.lit_latency.min()
            hazard = hazard + cfg.cross_venue_fade_per_ms * gap * r.fade_mult
        return 1.0 - np.exp(-hazard)

    def _walk(self, qty: float, venue_idx: List[int], res: StepResult, spray: bool) -> float:
        """Take liquidity on the given lit venues, cheapest price levels first."""
        cfg, tick, side = self.cfg, self.cfg.tick, self.side
        s0 = self.mid
        touch = s0 + side * self.spread_ticks * tick / 2.0
        fade = self._fade_probs(spray)
        depth = {}
        for i in venue_idx:
            d = self.take_depth[i]
            if self.uni[self.t, 4 + i] < fade[i]:
                d *= (1.0 - cfg.fade_depth_frac)
            depth[i] = d
        remaining, filled = qty, 0.0
        for k in range(cfg.n_levels):
            if remaining <= 1e-9:
                break
            price = touch + side * k * tick
            grow = 1.0 + cfg.level_depth_growth * k
            avail = {i: depth[i] * grow for i in venue_idx}
            total = sum(avail.values())
            if total <= 0:
                continue
            take = min(remaining, total)
            for i, a in avail.items():
                q = take * a / total
                if q <= 0:
                    continue
                v = self.lit[i]
                res.cost_vs_mid += side * (price - s0) * q
                res.fees += v.taker_fee * q
                res.venue_fills[v.name] = res.venue_fills.get(v.name, 0.0) + q
                if cfg.impact_feedback:
                    self.depleted[i] += q
            remaining -= take
            filled += take
        res.aggressive += filled
        return filled

    def _dark_events(self) -> None:
        """Exogenous dark-pool events for this step (independent of the agent).

        Contra liquidity may be resting in each pool. With some probability an
        informed trader is active; their information moves the price whether or not
        we trade. If the informed trader is on the contra side, they are the ones
        filling us, so a fill is followed by an adverse move (adverse selection).
        """
        r = self.regime
        self.dark_present, self.dark_contra = [], []
        self.dark_informed_contra, self._pending_adverse = [], 0.0
        for j, v in enumerate(self.dark):
            u = self.uni[self.t, 4 + self.n_lit + 3 * j: 4 + self.n_lit + 3 * j + 3]
            p_present = min(0.95, v.fill_prob * r.dark_fill_mult)
            contra = self.volume * self.cfg.dark_volume_frac * self.dark_vol_share[j] \
                * (-math.log(max(u[1], 1e-12)))
            informed = u[2] < min(0.95, v.informed_prob * r.informed_mult)
            direction = 1 if self.exo[self.t, 7 + j] > 0 else -1   # informed trader's side
            contra_informed = informed and direction == -self.side
            self.dark_present.append(u[0] < p_present)
            self.dark_contra.append(contra)
            self.dark_informed_contra.append(contra_informed)
            if informed:
                size = math.sqrt(min(1.0, contra / (0.05 * self.volume + 1e-9)))
                self._pending_adverse += direction * self.cfg.informed_move * self.step_vol * size

    def _dark(self, qty: float, j: int, res: StepResult, ping: bool) -> float:
        v = self.dark[j]
        present = self.dark_present[j]
        if ping:   # an IOC ping only meets part of the resting interest
            present = present and self.uni[self.t, 3] < 0.5
        if not present:
            return 0.0
        q = min(qty, self.dark_contra[j] * (0.5 if ping else 1.0))
        if q <= 0:
            return 0.0
        res.fees += v.taker_fee * q          # dark fills at the midpoint: zero spread cost
        res.dark += q
        res.venue_fills[v.name] = res.venue_fills.get(v.name, 0.0) + q
        markout = 0.0
        if self.dark_informed_contra[j]:
            size = math.sqrt(min(1.0, self.dark_contra[j] / (0.05 * self.volume + 1e-9)))
            markout = -self.cfg.informed_move * self.step_vol * size * 1e4   # bps, + = good
        res.dark_markouts[v.name] = markout
        res.adverse_cost += -markout * 1e-4 * self.mid * q
        return q

    def _passive(self, qty: float, venue_idx: List[int], res: StepResult,
                 mid_move_ticks: float, s0: float, contra_frac: float) -> float:
        """Resting limit orders at the near touch; filled by contra aggressive flow."""
        tick, side = self.cfg.tick, self.side
        limit = s0 - side * self.spread_ticks * tick / 2.0
        lit_flow = self.volume * (1.0 - self.cfg.dark_volume_frac) * contra_frac
        shares = self.lit_vol_share[venue_idx] / self.lit_vol_share[venue_idx].sum()
        filled = 0.0
        through = side * mid_move_ticks <= -self.spread_ticks / 2.0   # price traded through us
        away = max(0.0, side * mid_move_ticks)
        for i, w in zip(venue_idx, shares):
            q_i = qty * w
            if through:
                f = q_i
            else:
                avail = max(0.0, lit_flow * self.lit_vol_share[i] - self.join_depth[i])
                f = min(q_i, avail * math.exp(-0.7 * away))
            if f <= 0:
                continue
            v = self.lit[i]
            res.cost_vs_mid += side * (limit - s0) * f
            res.fees += v.maker_fee * f
            res.venue_fills[v.name] = res.venue_fills.get(v.name, 0.0) + f
            filled += f
        res.passive += filled
        return filled

    # ------------------------------------------------------------------
    def step(self, qty: float, route: int, style: int, force_complete: bool = False) -> StepResult:
        """Execute a child order then advance the market by one decision step.

        route: index into self.venues (lit venues first, then dark) or SPLIT_LIT.
        style: PASSIVE or AGGRESSIVE. For dark venues PASSIVE rests at the midpoint
        for the whole step; AGGRESSIVE pings the pool and sweeps the rest on lit.
        """
        cfg, r = self.cfg, self.regime
        res = StepResult(mid_before=self.mid, market_volume=self.volume)
        s0 = self.mid
        qty = max(0.0, qty)
        self._dark_events()
        all_lit = list(range(self.n_lit))
        passive_req, passive_route = 0.0, None

        if qty > 0:
            if force_complete:
                self._walk(qty, all_lit, res, spray=True)
            elif route == SPLIT_LIT or route < self.n_lit:
                idx = all_lit if route == SPLIT_LIT else [route]
                if style == AGGRESSIVE:
                    self._walk(qty, idx, res, spray=route == SPLIT_LIT)
                else:
                    passive_req, passive_route = qty, idx
            else:
                j = route - self.n_lit
                got = self._dark(qty, j, res, ping=style == AGGRESSIVE)
                if style == AGGRESSIVE and qty - got > 1e-9:
                    self._walk(qty - got, all_lit, res, spray=True)

        # Market evolves ------------------------------------------------
        z, sv = self.exo[self.t], self.step_vol
        beta = r.imbalance_signal
        noise = sv * math.sqrt(max(0.0, 1 - beta ** 2)) * z[0]
        if self.jump:
            noise += sv * r.jump_size * (1 if z[6] > 0 else -1)
        d_exog = sv * beta * math.tanh(self.I) / 0.46 + noise
        res.d_noise = noise + self._pending_adverse
        participation_aggr = res.aggressive / max(self.volume, 1.0)
        d_trans = d_perm = d_strat = 0.0
        if cfg.impact_feedback:
            new_J = cfg.transient_decay * self.J + self.side * cfg.transient_gamma * sv * participation_aggr
            d_trans = new_J - self.J
            self.J = new_J
            self.q_eff += res.aggressive + cfg.dark_impact_weight * res.dark
            new_P = self.side * cfg.perm_eta * r.daily_vol * math.sqrt(self.q_eff / cfg.adv)
            d_perm = new_P - self.P
            self.P = new_P
        self.x += d_exog
        self.A += self._pending_adverse
        mid_move_ticks = (math.exp(self.x + self.J + self.P + self.D + self.A) - s0) / cfg.tick

        # Passive fills depend on contra flow and on where the price went.
        if passive_req > 0:
            contra = 0.5 * (1.0 - 0.5 * math.tanh(self.I) * self.side)
            self._passive(passive_req, passive_route, res, mid_move_ticks, s0, contra)
            if cfg.impact_feedback:
                self.q_eff += cfg.passive_impact_weight * res.passive
                new_P = self.side * cfg.perm_eta * r.daily_vol * math.sqrt(self.q_eff / cfg.adv)
                d_perm += new_P - self.P
                self.P = new_P

        # Strategic response: others detect sustained participation and trade ahead.
        participation = (res.aggressive + res.passive + res.dark) / max(self.volume, 1.0)
        self.detector = cfg.detection_memory * self.detector + (1 - cfg.detection_memory) * participation
        excess = max(0.0, self.detector - cfg.detection_threshold)
        if cfg.impact_feedback and excess > 0:
            d_strat = self.side * cfg.strategic_strength * sv * excess
            self.D += d_strat
            self.I += self.side * 0.5 * excess

        res.filled = res.aggressive + res.passive + res.dark
        res.mid_after = self.mid
        res.d_exog, res.d_transient, res.d_permanent = d_exog, d_trans, d_perm
        res.d_strategic, res.d_adverse = d_strat, self._pending_adverse
        self.vwap_num += self.volume * 0.5 * (s0 + res.mid_after)
        self.vwap_den += self.volume

        # Advance latent state --------------------------------------------
        phi = r.imbalance_persistence
        self.I = phi * self.I + math.sqrt(1 - phi ** 2) * 0.6 * z[1]
        if cfg.impact_feedback:
            self.depleted *= (1.0 - r.resilience)
        else:
            self.depleted[:] = 0.0
        self.last_mult = self.vol_mult
        self._maybe_switch_regime()
        self.t += 1
        if self.t <= self.n_steps:
            self._prepare_step()
        return res

    def _maybe_switch_regime(self) -> None:
        name = self.regime.name
        if name not in _SWITCH_ORDER or self.uni[self.t, 1] >= self.cfg.regime_switch_prob:
            return
        i = _SWITCH_ORDER.index(name)
        j = i + (1 if self.uni[self.t, 2] < 0.5 else -1)
        j = min(max(j, 0), len(_SWITCH_ORDER) - 1)
        self.regime = REGIMES[_SWITCH_ORDER[j]]

    @property
    def market_vwap(self) -> float:
        return self.vwap_num / self.vwap_den if self.vwap_den > 0 else self.mid0
