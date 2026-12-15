"""Synthetic 2018-2023 trading calendar with stylised market regimes.

The proposal calls for historical data from January 2018 to December 2023 covering
the COVID crash, the January 2021 meme-stock episode and normal markets. Without a
licensed order-book feed we reproduce that structure: each business day gets a
regime label from a stylised history plus slowly drifting parameter multipliers, so
that a chronological train / validation / test split carries the same
non-stationarity a real dataset would. When real data is available, replace
`regime_for_row` with labels and parameters from `rlsor.data.calibration`.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import List, Optional, Sequence

import numpy as np
import pandas as pd

from rlsor.config import REGIMES, RegimeParams, TaskConfig

# (start, end, regime). Later entries override earlier ones.
_HISTORY = [
    ("2018-01-01", "2023-12-31", "normal"),
    ("2018-02-01", "2018-02-28", "volatile"),     # Volmageddon
    ("2018-02-05", "2018-02-09", "stressed"),
    ("2018-10-01", "2018-12-31", "volatile"),     # Q4 2018 sell-off
    ("2019-01-15", "2019-12-31", "calm"),
    ("2019-08-01", "2019-08-15", "volatile"),     # trade-war flare-up
    ("2020-02-24", "2020-04-30", "stressed"),     # COVID crash
    ("2020-05-01", "2020-11-15", "volatile"),
    ("2021-01-25", "2021-02-05", "meme"),         # GME / AMC
    ("2021-03-01", "2021-12-31", "calm"),
    ("2022-01-01", "2022-12-31", "volatile"),     # rate-hike bear market
    ("2022-06-10", "2022-06-17", "stressed"),
    ("2023-01-01", "2023-12-31", "normal"),
    ("2023-03-09", "2023-03-24", "stressed"),     # SVB / regional banks
    ("2023-06-01", "2023-12-31", "calm"),
]

# Parameters that receive slow day-to-day drift (non-stationarity).
_DRIFT_FIELDS = ("daily_vol", "spread_ticks", "depth_frac", "volume_mult",
                 "dark_fill_mult", "informed_mult", "resilience")
_RANDOMIZE_FIELDS = _DRIFT_FIELDS + ("hawkes_branching", "imbalance_signal", "jump_prob",
                                     "fade_mult")
_BOUNDS = {"hawkes_branching": (0.0, 0.9), "imbalance_signal": (0.0, 0.6),
           "resilience": (0.05, 0.95), "jump_prob": (0.0, 0.2)}


def build_calendar(start="2018-01-01", end="2023-12-31", seed: int = 2018) -> pd.DataFrame:
    """Return one row per business day with its regime and drifted parameters."""
    days = pd.bdate_range(start, end)
    labels = np.empty(len(days), dtype=object)
    for s, e, name in _HISTORY:
        mask = (days >= pd.Timestamp(s)) & (days <= pd.Timestamp(e))
        labels[mask] = name
    rng = np.random.default_rng(seed)
    # Slow AR(1) drift in log parameter multipliers: structural change over time.
    drift = np.zeros((len(days), len(_DRIFT_FIELDS)))
    for i in range(1, len(days)):
        drift[i] = 0.985 * drift[i - 1] + 0.035 * rng.standard_normal(len(_DRIFT_FIELDS))
    df = pd.DataFrame({"date": days, "regime": labels})
    for j, f in enumerate(_DRIFT_FIELDS):
        df[f"drift_{f}"] = np.exp(drift[:, j])
    return df


def regime_for_row(row: pd.Series) -> RegimeParams:
    base = REGIMES[row["regime"]]
    upd = {f: getattr(base, f) * row[f"drift_{f}"] for f in _DRIFT_FIELDS}
    return _clip(replace(base, **upd))


def randomize(params: RegimeParams, sd: float, rng: np.random.Generator) -> RegimeParams:
    """Domain randomization: multiplicative log-normal noise on regime parameters."""
    if sd <= 0:
        return params
    upd = {f: getattr(params, f) * float(np.exp(sd * rng.standard_normal()))
           for f in _RANDOMIZE_FIELDS}
    return _clip(replace(params, **upd))


def _clip(p: RegimeParams) -> RegimeParams:
    upd = {}
    for f, (lo, hi) in _BOUNDS.items():
        upd[f] = float(np.clip(getattr(p, f), lo, hi))
    upd["spread_ticks"] = max(1.0, p.spread_ticks)
    return replace(p, **upd)


@dataclass
class Scenario:
    """One parent order to execute."""
    date: pd.Timestamp
    regime: RegimeParams
    side: int            # +1 buy, -1 sell
    pct_adv: float       # parent order size as a fraction of ADV
    horizon: float       # minutes
    start_frac: float    # start time as a fraction of the trading session
    seed: int

    @property
    def regime_name(self) -> str:
        return self.regime.name


def intraday_profile(frac: np.ndarray | float) -> np.ndarray | float:
    """U-shaped intraday volume profile, normalised to mean 1 over the session."""
    x = 2.0 * np.asarray(frac) - 1.0
    return (1.0 + 1.6 * x ** 2) / (1.0 + 1.6 / 3.0)


def expected_volume(start_frac: float, horizon: float, session: float, adv: float,
                    volume_mult: float = 1.0) -> float:
    grid = start_frac + (np.arange(64) + 0.5) / 64 * horizon / session
    return adv * horizon / session * float(np.mean(intraday_profile(grid))) * volume_mult


class ScenarioSampler:
    """Draws parent orders from a date range of the calendar."""

    def __init__(self, calendar: pd.DataFrame, task: TaskConfig, adv: float,
                 session: float, period: Optional[Sequence[str]] = None,
                 regimes: Optional[Sequence[str]] = None, randomization: float = 0.0):
        cal = calendar
        if period is not None:
            cal = cal[(cal.date >= pd.Timestamp(period[0])) & (cal.date <= pd.Timestamp(period[1]))]
        if regimes is not None:
            cal = cal[cal.regime.isin(regimes)]
        if len(cal) == 0:
            raise ValueError("No calendar days match the requested period / regimes")
        self.cal = cal.reset_index(drop=True)
        self.task, self.adv, self.session = task, adv, session
        self.randomization = randomization

    def sample(self, rng: np.random.Generator, row_idx: Optional[int] = None,
               regime_override: Optional[str] = None) -> Scenario:
        i = int(rng.integers(len(self.cal))) if row_idx is None else row_idx
        row = self.cal.iloc[i]
        params = regime_for_row(row)
        if regime_override is not None:
            base = REGIMES[regime_override]
            params = regime_for_row(pd.Series({**row.to_dict(), "regime": regime_override}))
            params = replace(params, name=base.name)
        params = randomize(params, self.randomization, rng)
        t = self.task
        for _ in range(100):
            horizon = float(np.exp(rng.uniform(np.log(t.horizon_range[0]), np.log(t.horizon_range[1]))))
            pct = float(np.exp(rng.uniform(np.log(t.pct_adv_range[0]), np.log(t.pct_adv_range[1]))))
            start = float(rng.uniform(0.0, max(0.0, 1.0 - horizon / self.session)))
            vol = expected_volume(start, horizon, self.session, self.adv, params.volume_mult)
            if pct * self.adv <= t.max_participation * vol:
                break
        side = 1 if rng.random() < 0.5 else -1
        return Scenario(row["date"], params, side, pct, horizon, start,
                        int(rng.integers(2 ** 31 - 1)))

    def sequential(self, rng: np.random.Generator, per_day: int = 2,
                   regime_override: Optional[str] = None) -> List[Scenario]:
        """Scenarios in date order (keeps the serial dependence of a real test period)."""
        out = []
        for i in range(len(self.cal)):
            for _ in range(per_day):
                out.append(self.sample(rng, row_idx=i, regime_override=regime_override))
        return out
