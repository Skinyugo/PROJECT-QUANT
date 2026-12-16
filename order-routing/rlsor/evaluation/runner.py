"""Run any strategy over a list of scenarios and collect per-order summaries."""
from __future__ import annotations

from typing import Iterable, Sequence

import pandas as pd

from rlsor.agents.baselines import Strategy


def run_strategy(env, strategy: Strategy, scenarios: Iterable) -> pd.DataFrame:
    rows = []
    for i, sc in enumerate(scenarios):
        obs = env.reset(sc)
        strategy.reset(env)
        done = False
        while not done:
            obs, _, done, info = env.step_order(*strategy.act(env, obs))
        s = info["summary"]
        s["scenario"] = i
        s["strategy"] = strategy.name
        rows.append(s)
    return pd.DataFrame(rows)


def run_all(env, strategies: Sequence[Strategy], scenarios: Sequence) -> pd.DataFrame:
    return pd.concat([run_strategy(env, s, scenarios) for s in strategies], ignore_index=True)
