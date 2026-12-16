"""Calibrate simulator regime parameters from limit-order-book data.

Works with LOBSTER-format files (message + orderbook CSVs, https://lobsterdata.com),
the most common academic source of NASDAQ order-book data, or with any DataFrame
holding the same columns. Estimates are computed on fixed time bars:

    daily_vol            std of bar mid returns, scaled to a 6.5h day
    spread_ticks         mean quoted spread in ticks
    depth_frac           mean touch depth (bid+ask)/2 relative to bar volume
    imbalance_persistence  AR(1) coefficient of bar-end touch imbalance
    imbalance_signal     correlation of imbalance with the next bar return
    hawkes_branching     AR(1) coefficient of log bar trade counts (proxy for
                         self-excitation; a full Hawkes MLE can replace it)
    jump_prob / jump_size  share and size of |return| > 4 robust sigmas

The result plugs into `RegimeParams` (e.g. one fit per month gives a real
regime calendar to replace the stylised one in `rlsor.market.calendar`).
"""
from __future__ import annotations

from dataclasses import replace
from typing import Dict

import numpy as np
import pandas as pd

from rlsor.config import REGIMES, RegimeParams

MESSAGE_COLS = ["time", "type", "order_id", "size", "price", "direction"]


def load_lobster(message_csv: str, orderbook_csv: str, levels: int = 1,
                 price_scale: float = 1e4) -> pd.DataFrame:
    msg = pd.read_csv(message_csv, header=None, names=MESSAGE_COLS, usecols=range(6))
    cols = []
    for k in range(1, levels + 1):
        cols += [f"ask_px_{k}", f"ask_sz_{k}", f"bid_px_{k}", f"bid_sz_{k}"]
    ob = pd.read_csv(orderbook_csv, header=None, names=cols, usecols=range(4 * levels))
    df = pd.concat([msg, ob], axis=1)
    for c in df.columns:
        if c == "price" or "_px_" in c:
            df[c] = df[c] / price_scale
    return df


def estimate_params(df: pd.DataFrame, tick: float = 0.01, bar_seconds: float = 60.0,
                    session_seconds: float = 23400.0) -> Dict[str, float]:
    """`df` needs: time (s), type (4/5 = executions), size, ask/bid px & size level 1."""
    d = df.copy()
    d["mid"] = 0.5 * (d["ask_px_1"] + d["bid_px_1"])
    d["spread"] = d["ask_px_1"] - d["bid_px_1"]
    d["bar"] = (d["time"] // bar_seconds).astype(int)
    exe = d[d["type"].isin([4, 5])]
    bars = d.groupby("bar").agg(mid=("mid", "last"), spread=("spread", "mean"),
                                ask_sz=("ask_sz_1", "mean"), bid_sz=("bid_sz_1", "mean"),
                                bid_end=("bid_sz_1", "last"), ask_end=("ask_sz_1", "last"))
    vol = exe.groupby("bar")["size"].sum().reindex(bars.index, fill_value=0.0)
    cnt = exe.groupby("bar")["size"].count().reindex(bars.index, fill_value=0)
    r = np.log(bars["mid"]).diff().dropna()
    imb = ((bars["bid_end"] - bars["ask_end"]) / (bars["bid_end"] + bars["ask_end"])).fillna(0)
    bars_per_day = session_seconds / bar_seconds

    sigma = r.std()
    mad = 1.4826 * np.median(np.abs(r - r.median()))
    jumps = np.abs(r) > 4 * max(mad, 1e-12)
    ac = lambda x: float(pd.Series(x).autocorr(1)) if len(x) > 3 else 0.0  # noqa: E731
    nxt = r.shift(-1).reindex(imb.index)
    valid = nxt.notna()
    signal = float(np.corrcoef(imb[valid], nxt[valid])[0, 1]) if valid.sum() > 3 else 0.0
    depth = 0.5 * (bars["ask_sz"] + bars["bid_sz"])
    return {
        "daily_vol": float(sigma * np.sqrt(bars_per_day)),
        "spread_ticks": float(bars["spread"].mean() / tick),
        "depth_frac": float(depth.mean() / max(vol.mean(), 1.0)),
        "imbalance_persistence": float(np.clip(ac(imb), 0, 0.99)),
        "imbalance_signal": float(np.clip(signal, 0, 0.9)),
        "hawkes_branching": float(np.clip(ac(np.log1p(cnt)), 0, 0.9)),
        "jump_prob": float(jumps.mean()),
        "jump_size": float(np.abs(r[jumps]).mean() / sigma) if jumps.any() else 3.0,
        "volume_per_day": float(vol.sum() * bars_per_day / max(len(bars), 1)),
    }


def to_regime(est: Dict[str, float], name: str = "calibrated",
              template: str = "normal", normal_volume: float | None = None) -> RegimeParams:
    base = REGIMES[template]
    upd = {k: v for k, v in est.items() if hasattr(base, k)}
    if normal_volume:
        upd["volume_mult"] = est["volume_per_day"] / normal_volume
    return replace(base, name=name, **upd)


def synthetic_lobster(n_seconds: int = 23400, seed: int = 0, tick: float = 0.01,
                      daily_vol: float = 0.015, spread_ticks: int = 2) -> pd.DataFrame:
    """Small synthetic LOBSTER-like frame used for tests and examples."""
    rng = np.random.default_rng(seed)
    t = np.sort(rng.uniform(0, n_seconds, n_seconds * 2))
    step_vol = daily_vol / np.sqrt(len(t))
    mid = 100 * np.exp(np.cumsum(step_vol * rng.standard_normal(len(t))))
    mid = np.round(mid / tick) * tick + (tick / 2 if spread_ticks % 2 else 0)
    half = spread_ticks * tick / 2
    typ = np.where(rng.random(len(t)) < 0.3, 4, 1)
    return pd.DataFrame({
        "time": t, "type": typ, "order_id": np.arange(len(t)),
        "size": rng.integers(100, 500, len(t)), "price": mid,
        "direction": rng.choice([-1, 1], len(t)),
        "ask_px_1": mid + half, "bid_px_1": mid - half,
        "ask_sz_1": rng.integers(500, 3000, len(t)), "bid_sz_1": rng.integers(500, 3000, len(t)),
    })
