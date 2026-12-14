"""Portfolio accounting and performance measures.

Timing (as in the original protocol): decide after week t's close, fill at week t+1's open,
mark at week t+1's close. Cash earns the 3-month Treasury rate known at the decision.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from .data import WEEKS_PER_YEAR, Panel


@dataclass
class State:
    t: int                          # index of the week just closed (decision time)
    w: np.ndarray                   # current weights at week t's close (after drift)
    equity: list[float] = field(default_factory=lambda: [1.0])
    rets: list[float] = field(default_factory=list)


# decide(t, state) -> target weights (fractions of portfolio value) or None to leave holdings alone
Decide = Callable[[int, State], Optional[np.ndarray]]
# cost(t, idx, trade, account_usd) -> cost per unit traded for each asset (fraction of notional)
CostFn = Callable[[int, list, np.ndarray, float], np.ndarray]


def run(p: Panel, idx: list[int], decide: Decide, t0: int, t1: int, cost: CostFn,
        account_usd: float = 10_000.0, cost_mult: float = 1.0, size_at: str = "dollars") -> dict:
    n = len(idx)
    st = State(t=t0, w=np.zeros(n))
    out = {k: [] for k in ("ret", "turnover", "cost", "gross", "delay", "w", "trade")}
    for t in range(t0, t1):
        st.t = t
        target = decide(t, st)
        O, C0, C1 = p.O[t + 1, idx], p.C[t, idx], p.C[t + 1, idx]
        rf = p.rf[t]
        cash = 1.0 - st.w.sum()
        at_open = st.w * O / C0                         # holdings valued at the next open
        v_open = cash + at_open.sum()
        w_open = at_open / v_open
        if target is None:
            w_new, trade = w_open, np.zeros(n)
        else:
            w_new = np.asarray(target, float)
            if size_at == "close":                      # share counts fixed at the decision close
                w_new = w_new * (O / C0) / v_open
            elif size_at == "dollars":                  # dollar amounts fixed at the decision close
                w_new = (at_open + (w_new - st.w)) / v_open
            trade = w_new - w_open
        unit = cost(t, idx, trade, account_usd * st.equity[-1] * v_open) * cost_mult
        c = float(np.sum(np.abs(trade) * unit))         # fraction of value at the open
        cash_new = 1.0 - w_new.sum()
        v_close = v_open * (np.sum(w_new * C1 / O) + cash_new * (1 + rf) - c)
        gross = v_open * (np.sum(w_new * C1 / O) + cash_new * (1 + rf))
        # what the trade lost or gained by filling at the open instead of the decision close
        delay = float(np.sum(trade * (O / C0 - 1))) if target is not None else 0.0
        r = v_close - 1.0
        hold = w_new * C1 / O * v_open
        st.w = hold / (1.0 + r)
        st.equity.append(st.equity[-1] * (1 + r))
        st.rets.append(r)
        out["ret"].append(r); out["gross"].append(gross - 1.0); out["turnover"].append(0.5 * np.abs(trade).sum())
        out["cost"].append(c * v_open); out["delay"].append(delay); out["w"].append(w_new)
        out["trade"].append(trade)
    res = {k: np.array(v) for k, v in out.items()}
    res["rf"] = p.rf[t0:t1]
    res["dates"] = p.dates[t0 + 1: t1 + 1]
    st.t = t1
    res["state"] = st                                   # holdings at the last close, for the next decision
    return res


def summary(ret, rf, turnover, cost) -> dict:
    ret, rf = np.asarray(ret), np.asarray(rf)
    n = len(ret)
    ex = ret - rf
    curve = np.cumprod(np.r_[1.0, 1 + ret])
    dd = curve / np.maximum.accumulate(curve) - 1
    cagr = curve[-1] ** (WEEKS_PER_YEAR / n) - 1
    down = np.sqrt(np.mean(np.minimum(ex, 0) ** 2))
    a = np.sqrt(WEEKS_PER_YEAR)
    return {"weeks": n, "cum_return": round(curve[-1] - 1, 4), "cagr": round(cagr, 4),
            "vol": round(ret.std(ddof=1) * a, 4), "sharpe": round(ex.mean() / ex.std(ddof=1) * a, 4),
            "sortino": round(ex.mean() / down * a, 4), "max_dd": round(dd.min(), 4),
            "calmar": round(cagr / abs(dd.min()), 4), "worst_week": round(ret.min(), 4),
            "hit_rate": round(float((ret > 0).mean()), 4),
            "turnover_pa": round(float(np.mean(turnover)) * WEEKS_PER_YEAR, 4),
            "cost_bps_pa": round(float(np.mean(cost)) * WEEKS_PER_YEAR * 1e4, 4)}


def metrics(res: dict) -> dict:
    return summary(res["ret"], res["rf"], res["turnover"], res["cost"])
