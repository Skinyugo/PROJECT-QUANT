"""Execution-quality metrics and cost decomposition tables (objective 5)."""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

COMPONENTS = ["spread_bps", "fees_bps", "timing_bps", "transient_bps", "permanent_bps",
              "strategic_bps", "info_bps", "opportunity_bps"]
COMPONENT_LABELS = {
    "spread_bps": "Spread / book walking",
    "fees_bps": "Fees & rebates",
    "timing_bps": "Market drift (timing)",
    "transient_bps": "Transient impact",
    "permanent_bps": "Permanent impact",
    "strategic_bps": "Front-running by others",
    "info_bps": "Informed-flow moves",
    "opportunity_bps": "Unfilled penalty",
}


def cvar(x: np.ndarray, q: float = 0.95) -> float:
    x = np.sort(np.asarray(x))
    k = max(1, int(np.ceil((1 - q) * len(x))))
    return float(x[-k:].mean())


def summary_table(df: pd.DataFrame, by: Optional[str] = None,
                  risk_lambda: float = 0.5) -> pd.DataFrame:
    """Per-strategy summary. Risk-adjusted cost = mean + lambda * std (mean-variance)."""
    keys = ["strategy"] if by is None else [by, "strategy"]

    def agg(g):
        x = g["is_bps"].to_numpy()
        return pd.Series({
            "n": len(g),
            "IS mean": x.mean(),
            "IS median": np.median(x),
            "IS std": x.std(ddof=1),
            "CVaR95": cvar(x),
            "Risk-adj": x.mean() + risk_lambda * x.std(ddof=1),
            "VWAP slip": g["vwap_slippage_bps"].mean(),
            "Fill rate": g["fill_rate"].mean(),
            "Passive %": 100 * g["passive_frac"].mean(),
            "Dark %": 100 * g["dark_frac"].mean(),
        })

    return df.groupby(keys).apply(agg, include_groups=False).sort_values(
        keys[:-1] + ["IS mean"] if by else ["IS mean"])


def decomposition_table(df: pd.DataFrame) -> pd.DataFrame:
    t = df.groupby("strategy")[COMPONENTS + ["is_bps"]].mean()
    return t.rename(columns={**COMPONENT_LABELS, "is_bps": "Total IS"}).sort_values("Total IS")


def size_bucket(pct_adv: pd.Series) -> pd.Series:
    bins = [0, 0.02, 0.05, 0.10, 1.0]
    labels = ["1-2% ADV", "2-5% ADV", "5-10% ADV", "10-20% ADV"]
    return pd.cut(pct_adv, bins=bins, labels=labels)


def horizon_bucket(h: pd.Series) -> pd.Series:
    return pd.cut(h, bins=[0, 15, 60, 120, 1e9], labels=["5-15m", "15-60m", "1-2h", "2-4h"])
