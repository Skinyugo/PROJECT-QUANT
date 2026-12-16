"""Statistical inference for paired execution-cost comparisons (objective 5).

Execution costs are serially correlated (consecutive orders share market
conditions) and heavy-tailed, so naive t-tests overstate significance. We use:

* Diebold-Mariano test on the cost differential with a Newey-West (HAC)
  standard error, Bartlett kernel and automatic lag length;
* the stationary bootstrap (Politis & Romano 1994) for confidence intervals that
  respect temporal dependence;
* the Wilcoxon signed-rank test as a distribution-free check;
* Holm-Bonferroni adjustment across all baseline x subset comparisons.
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats as st


def newey_west_se(x: np.ndarray, lags: Optional[int] = None) -> float:
    x = np.asarray(x, float)
    n = len(x)
    if n < 3:
        return float("nan")
    if lags is None:
        lags = int(math.floor(4 * (n / 100.0) ** (2.0 / 9.0)))
    u = x - x.mean()
    s = u @ u / n
    for l in range(1, lags + 1):
        w = 1.0 - l / (lags + 1.0)
        s += 2.0 * w * (u[l:] @ u[:-l]) / n
    return math.sqrt(max(s, 1e-18) / n)


def diebold_mariano(d: np.ndarray, lags: Optional[int] = None) -> Dict[str, float]:
    """Two-sided DM test that the mean loss differential d is zero."""
    d = np.asarray(d, float)
    se = newey_west_se(d, lags)
    t = d.mean() / se if se > 0 else float("nan")
    p = 2 * (1 - st.t.cdf(abs(t), df=len(d) - 1))
    return {"mean": float(d.mean()), "se_hac": se, "t": float(t), "p": float(p)}


def stationary_bootstrap(x: np.ndarray, stat=np.mean, B: int = 2000,
                         mean_block: Optional[float] = None, seed: int = 0) -> np.ndarray:
    """Bootstrap distribution of `stat` using random-length circular blocks."""
    x = np.asarray(x, float)
    n = len(x)
    if mean_block is None:
        mean_block = max(1.0, n ** (1.0 / 3.0))
    p = 1.0 / mean_block
    rng = np.random.default_rng(seed)
    out = np.empty(B)
    for b in range(B):
        idx = np.empty(n, dtype=int)
        idx[0] = rng.integers(n)
        new_block = rng.random(n) < p
        starts = rng.integers(n, size=n)
        for i in range(1, n):
            idx[i] = starts[i] if new_block[i] else (idx[i - 1] + 1) % n
        out[b] = stat(x[idx])
    return out


def bootstrap_ci(x: np.ndarray, alpha: float = 0.05, **kw) -> tuple:
    dist = stationary_bootstrap(x, **kw)
    return float(np.quantile(dist, alpha / 2)), float(np.quantile(dist, 1 - alpha / 2))


def holm(pvals: Sequence[float]) -> np.ndarray:
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def paired_comparison(df: pd.DataFrame, ref: str, metric: str = "is_bps",
                      by: Optional[str] = None, B: int = 1000) -> pd.DataFrame:
    """Compare `ref` against every other strategy on the same scenarios.

    Differences are baseline minus reference, so positive = reference is cheaper.
    Scenarios must be in chronological order for the HAC / block bootstrap to be
    meaningful (the evaluation scenarios are generated that way).
    """
    rows = []
    groups = [(None, df)] if by is None else list(df.groupby(by))
    for g, sub in groups:
        piv = sub.pivot_table(index="scenario", columns="strategy", values=metric).sort_index()
        if ref not in piv:
            continue
        for other in piv.columns:
            if other == ref:
                continue
            d = (piv[other] - piv[ref]).dropna().to_numpy()
            if len(d) < 10:
                continue
            dm = diebold_mariano(d)
            lo, hi = bootstrap_ci(d, B=B)
            try:
                w_p = float(st.wilcoxon(d).pvalue)
            except ValueError:
                w_p = float("nan")
            rows.append({by or "subset": g if g is not None else "all", "baseline": other,
                         "n": len(d), "saving_bps": dm["mean"], "ci_lo": lo, "ci_hi": hi,
                         "se_hac": dm["se_hac"], "dm_t": dm["t"], "p_dm": dm["p"],
                         "p_wilcoxon": w_p, "win_rate": float(np.mean(d > 0))})
    out = pd.DataFrame(rows)
    if len(out):
        out["p_holm"] = holm(out["p_dm"].to_numpy())
        out["significant_5pct"] = out["p_holm"] < 0.05
    return out
