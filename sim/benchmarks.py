"""The six simple benchmark strategies from the original evaluation, rebuilt and matched to its curves."""
from __future__ import annotations

import numpy as np

from .data import CORE, Panel

LABELS = {"buy_hold_spy": "Buy & hold SPY", "equal_weight_hold": "Equal weight, buy & hold",
          "equal_weight_qtr": "Equal weight, quarterly rebalance", "sixty_forty_qtr": "60/40 SPY/IEF, quarterly",
          "sma40_trend": "40-week moving-average trend", "inverse_vol_monthly": "Inverse volatility, monthly"}


def strategies(p: Panel, t0: int, universe: list[str] = CORE) -> dict:
    idx = p.idx(universe)
    n = len(idx)
    r = p.C[1:] / p.C[:-1] - 1
    ew = np.full(n, 1 / n)
    spy = np.eye(n)[universe.index("SPY")]
    w64 = 0.6 * spy + 0.4 * np.eye(n)[universe.index("IEF")]

    def sma40(t, s):
        on = p.C[t, idx] > p.C[t - 39: t + 1, idx].mean(0)
        return on / n                                    # fixed 1/N slot, cash when below trend

    def inverse_vol(t, s):
        if (t - t0) % 4:
            return None
        w = 1 / r[t - 13: t, idx].std(0, ddof=1)
        return w / w.sum()

    return {"buy_hold_spy": lambda t, s: spy if t == t0 else None,
            "equal_weight_hold": lambda t, s: ew if t == t0 else None,
            "equal_weight_qtr": lambda t, s: ew if (t - t0) % 13 == 0 else None,
            "sixty_forty_qtr": lambda t, s: w64 if (t - t0) % 13 == 0 else None,
            "sma40_trend": sma40, "inverse_vol_monthly": inverse_vol}
