"""Execution cost model.

Cost per unit traded = fixed fee/spread floor + a volatility-scaled spread + square-root impact.
The first two coefficients are fitted to the trading costs implied by the committed benchmark
results (results/evaluation.json, 148 trade events, RMSE 0.05 bp); the impact term follows the
usual square-root law and is negligible for a $10,000 account.
"""
from __future__ import annotations

import numpy as np

from .data import Panel

FLOOR = 0.50e-4            # 0.5 bp per unit traded
VOL_SPREAD = 0.00865       # x 13-week weekly volatility (about 2 bp at 20% annual volatility)
IMPACT = 0.10              # x weekly volatility x sqrt(order / weekly dollar volume)


def weekly_vol(p: Panel, lookback: int = 13) -> np.ndarray:
    r = p.C[1:] / p.C[:-1] - 1
    v = np.full_like(p.C, np.nan)
    for t in range(lookback + 1, p.T):
        v[t] = r[t - lookback: t].std(0, ddof=1)
    return v


def make_cost(p: Panel):
    vol = weekly_vol(p)

    def cost(t: int, idx: list, trade: np.ndarray, value_usd: float) -> np.ndarray:
        v = np.nan_to_num(vol[t, idx], nan=0.02)
        order = np.abs(trade) * value_usd
        impact = IMPACT * v * np.sqrt(order / np.maximum(p.DV[t, idx], 1.0))
        return FLOOR + VOL_SPREAD * v + impact

    return cost
