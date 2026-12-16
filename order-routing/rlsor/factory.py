"""Helpers that wire the calendar, samplers and environments together."""
from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np

from rlsor.config import Config
from rlsor.env.execution_env import ExecutionEnv
from rlsor.market.calendar import ScenarioSampler, build_calendar

_CAL = None


def calendar():
    global _CAL
    if _CAL is None:
        _CAL = build_calendar()
    return _CAL


def sampler(cfg: Config, period: Sequence[str], regimes: Optional[Sequence[str]] = None,
            randomization: float = 0.0) -> ScenarioSampler:
    return ScenarioSampler(calendar(), cfg.task, cfg.market.adv, cfg.market.session_minutes,
                           period=period, regimes=regimes, randomization=randomization)


def train_envs(cfg: Config, n: int, randomization: Optional[float] = None) -> List[ExecutionEnv]:
    dr = cfg.task.domain_randomization if randomization is None else randomization
    s = sampler(cfg, cfg.train.train_period, randomization=dr)
    return [ExecutionEnv(cfg, s, seed=cfg.train.seed * 1000 + i) for i in range(n)]


def scenarios(cfg: Config, period: Sequence[str], n: Optional[int] = None, seed: int = 0,
              per_day: int = 1, regime_override: Optional[str] = None,
              regimes: Optional[Sequence[str]] = None):
    """Fixed evaluation scenarios. With n=None, every day of the period in date order."""
    s = sampler(cfg, period, regimes=regimes)
    rng = np.random.default_rng(seed)
    if n is None:
        return s.sequential(rng, per_day=per_day, regime_override=regime_override)
    return [s.sample(rng, regime_override=regime_override) for _ in range(n)]
