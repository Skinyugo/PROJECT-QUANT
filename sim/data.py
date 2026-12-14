"""Offline data layer: the weekly panel built only from the CSVs committed in data/raw/.

No network calls. Prices are Alpha Vantage weekly bars already in the repository; open, high
and low are put on the adjusted-close basis so dividends and splits are included.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

CORE = ["SPY", "QQQ", "IWM", "EFA", "EEM", "TLT", "IEF", "GLD", "VNQ", "XLE"]
POOL_16 = CORE + ["XLK", "XLF", "XLV", "XLU", "XLP", "XLY"]
PANEL_START, DATA_END = "2004-11-26", "2026-11-06"
WARMUP = 52                        # weeks of history before the first decision
TRAIN_END, VAL_END = "2016-12-30", "2019-12-27"
WEEKS_PER_YEAR = 52


@dataclass
class Panel:
    dates: pd.DatetimeIndex
    assets: list[str]
    O: np.ndarray                  # adjusted open   (T, N)
    H: np.ndarray
    L: np.ndarray
    C: np.ndarray                  # adjusted close
    DV: np.ndarray                 # dollar volume (raw close x shares)
    rf: np.ndarray                 # weekly risk-free rate known at each week's close (T,)
    y3m: np.ndarray                # 3-month Treasury yield, percent
    y10: np.ndarray                # 10-year Treasury yield, percent
    missing: list[str]

    @property
    def T(self) -> int:
        return len(self.dates)

    def idx(self, syms) -> list[int]:
        return [self.assets.index(s) for s in syms]

    def at(self, date: str) -> int:
        return int(self.dates.get_loc(pd.Timestamp(date)))

    @property
    def splits(self) -> dict[str, tuple[int, int]]:
        """(index of first decision, index of last result) for each period."""
        a, b, c = WARMUP, self.at(TRAIN_END), self.at(VAL_END)
        return {"train": (a, b), "val": (b, c), "test": (c, self.T - 1)}


def _bars(sym: str) -> pd.DataFrame:
    d = pd.read_csv(RAW / f"{sym}.csv", parse_dates=["timestamp"]).sort_values("timestamp")
    d = d[(d.timestamp >= PANEL_START) & (d.timestamp <= DATA_END)].set_index("timestamp")
    f = d["adjusted close"] / d["close"]
    return pd.DataFrame({"O": d["open"] * f, "H": d["high"] * f, "L": d["low"] * f,
                         "C": d["adjusted close"], "DV": d["close"] * d["volume"]})


def _yield(name: str, dates: pd.DatetimeIndex) -> np.ndarray:
    y = pd.read_csv(RAW / f"{name}.csv", parse_dates=["timestamp"]).sort_values("timestamp")
    y = y.set_index("timestamp")["value"].astype(float)
    return np.array([y.asof(d) for d in dates])


def load_panel(pool: list[str] = POOL_16) -> Panel:
    have = [s for s in pool if (RAW / f"{s}.csv").exists()]
    missing = [s for s in pool if s not in have]
    frames = {s: _bars(s) for s in have}
    dates = frames[have[0]].index
    for f in frames.values():
        dates = dates.intersection(f.index)
    stack = lambda k: np.column_stack([frames[s].loc[dates, k].to_numpy(float) for s in have])
    y3m, y10 = _yield("UST3M", dates), _yield("UST10Y", dates)
    p = Panel(dates=dates, assets=have, O=stack("O"), H=stack("H"), L=stack("L"), C=stack("C"),
              DV=stack("DV"), rf=y3m / 100 / WEEKS_PER_YEAR, y3m=y3m, y10=y10, missing=missing)
    assert not np.isnan(p.C).any(), "missing prices in the panel"
    return p
