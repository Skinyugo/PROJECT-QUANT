"""Benchmark execution strategies (objective 6).

Every strategy implements `reset(env)` and `act(env, obs) -> (qty, route, style)`
and runs in the same environment as the RL agent, so all costs are measured the
same way. Schedule-based strategies send marketable child orders through a naive
router that sprays every lit venue (SPLIT_LIT), as a typical EMS default does.
"""
from __future__ import annotations

import math
from typing import Sequence, Tuple

import numpy as np

from rlsor.market.calendar import intraday_profile
from rlsor.market.simulator import AGGRESSIVE, PASSIVE, SPLIT_LIT

Order = Tuple[float, int, int]


class Strategy:
    name = "strategy"

    def reset(self, env) -> None:
        pass

    def act(self, env, obs: np.ndarray) -> Order:
        raise NotImplementedError


class TWAP(Strategy):
    name = "TWAP"

    def act(self, env, obs):
        return env.R / (env.n_steps - env.t), SPLIT_LIT, AGGRESSIVE


class VWAP(Strategy):
    """Slices in proportion to the historical (U-shaped) intraday volume profile."""
    name = "VWAP"

    def reset(self, env):
        sc, n = env.sc, env.n_steps
        frac = sc.start_frac + (np.arange(n) + 0.5) * env.sim.dt / env.cfg.market.session_minutes
        self.w = intraday_profile(np.minimum(frac, 1.0))

    def act(self, env, obs):
        w = self.w[env.t:]
        return env.R * w[0] / w.sum(), SPLIT_LIT, AGGRESSIVE


class POV(Strategy):
    """Participates at a fixed rate of the volume observed in the previous step."""
    name = "POV"

    def reset(self, env):
        exp_total = sum(env.sim.expected_step_volume(k) for k in range(env.n_steps))
        self.rate = min(0.5, 1.1 * env.X / exp_total)
        self.last_vol = env.sim.expected_step_volume(0)

    def act(self, env, obs):
        q = self.rate * self.last_vol
        self.last_vol = env.sim.volume  # volume of the step about to trade (seen afterwards)
        return q, SPLIT_LIT, AGGRESSIVE


class AlmgrenChriss(Strategy):
    """Mean-variance optimal trajectory x(t) = X sinh(k(T-t)) / sinh(kT).

    The urgency kT summarises risk aversion, volatility and temporary impact
    (k = sqrt(lambda sigma^2 / eta)). kT -> 0 recovers TWAP.
    """

    def __init__(self, urgency: float = 1.5):
        self.urgency = urgency
        self.name = f"AC(kT={urgency:g})"

    def reset(self, env):
        n, k = env.n_steps, self.urgency
        t = np.arange(n + 1) / n
        self.traj = env.X * np.sinh(k * (1 - t)) / math.sinh(k)

    def act(self, env, obs):
        target = self.traj[env.t + 1]
        return max(0.0, env.R - target), SPLIT_LIT, AGGRESSIVE


class HeuristicSOR(Strategy):
    """Rule-based smart order router of the kind used in practice.

    Follows a TWAP schedule; posts passively across lit venues when on schedule,
    pings the broker dark pool every third step, takes liquidity when the book
    imbalance warns of an adverse move, and catches up aggressively when behind.
    """
    name = "HeuristicSOR"

    def act(self, env, obs):
        n, t = env.n_steps, env.t
        neutral = env.R / (n - t)
        target_remaining = env.X * (n - t - 1) / n
        deficit = env.R - neutral - target_remaining
        imbalance = float(np.mean(obs[8:11]))   # side-adjusted: > 0 means price likely to move away
        dark_route = env.n_lit                  # DARK_A
        if deficit > 0.5 * env.X / n:
            return neutral + deficit, SPLIT_LIT, AGGRESSIVE
        if imbalance > 0.3:
            return neutral, SPLIT_LIT, AGGRESSIVE
        if t % 3 == 0:
            return neutral, dark_route, AGGRESSIVE
        return neutral, SPLIT_LIT, PASSIVE


class MLSignalRouter(Strategy):
    """Supervised-learning baseline: predict the next move, then apply fixed rules.

    A logistic regression on order-book features predicts whether the price will
    move against the order in the next step (the 'predict then act' approach the
    proposal argues is mis-aligned with execution cost). Fitted with `fit`.
    """
    name = "MLSignal"
    FEATURES = [5, 6, 7, 8, 9, 10, 21, 22]

    def __init__(self, weights: np.ndarray | None = None):
        self.w = weights

    @classmethod
    def fit(cls, env, scenarios: Sequence, l2: float = 1e-2, iters: int = 300):
        X, y = [], []
        twap = TWAP()
        for sc in scenarios:
            obs = env.reset(sc)
            done = False
            while not done:
                s_t = env.sim.mid
                o2, _, done, _ = env.step_order(*twap.act(env, obs))
                X.append(obs[cls.FEATURES])
                y.append(float(env.side * (env.sim.mid - s_t) > 0))
                obs = o2
        X = np.c_[np.ones(len(X)), np.asarray(X)]
        y = np.asarray(y)
        w = np.zeros(X.shape[1])
        for _ in range(iters):   # Newton-Raphson for L2-regularised logistic regression
            p = 1 / (1 + np.exp(-X @ w))
            g = X.T @ (p - y) / len(y) + l2 * w
            H = (X * (p * (1 - p))[:, None]).T @ X / len(y) + l2 * np.eye(len(w))
            step = np.linalg.solve(H, g)
            w -= step
            if np.abs(step).max() < 1e-8:
                break
        p = 1 / (1 + np.exp(-X @ w))
        acc = float(np.mean((p > 0.5) == y))
        model = cls(w)
        model.train_accuracy = acc
        return model

    def prob_adverse(self, obs):
        x = np.r_[1.0, obs[self.FEATURES]]
        return 1 / (1 + math.exp(-float(x @ self.w)))

    def act(self, env, obs):
        n, t = env.n_steps, env.t
        neutral = env.R / (n - t)
        deficit = env.R - neutral - env.X * (n - t - 1) / n
        p = self.prob_adverse(obs)
        if deficit > 0.5 * env.X / n:
            return neutral + deficit, SPLIT_LIT, AGGRESSIVE
        if p > 0.6:
            return 1.5 * neutral, SPLIT_LIT, AGGRESSIVE
        if p < 0.4:
            return neutral, SPLIT_LIT, PASSIVE
        return neutral, SPLIT_LIT, AGGRESSIVE


def default_baselines():
    return [TWAP(), VWAP(), POV(), AlmgrenChriss(1.5), HeuristicSOR()]
