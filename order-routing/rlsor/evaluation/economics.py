"""Economic significance, capacity and latency analysis (objective 7)."""
from __future__ import annotations

import time
from typing import Sequence

import numpy as np
import pandas as pd
import torch


def dollar_savings(saving_bps: float, aum: Sequence[float] = (1e9, 1e10, 5e10),
                   turnover: Sequence[float] = (0.5, 1.0, 2.0)) -> pd.DataFrame:
    """Annual savings = bps saved x traded notional (AUM x turnover)."""
    rows = []
    for a in aum:
        for t in turnover:
            rows.append({"AUM ($bn)": a / 1e9, "Annual turnover": t,
                         "Traded notional ($bn)": a * t / 1e9,
                         "Annual saving ($m)": saving_bps * 1e-4 * a * t / 1e6})
    return pd.DataFrame(rows)


def capacity_curve(df: pd.DataFrame, ref: str, baseline: str, bucket_col: str) -> pd.DataFrame:
    piv = df.pivot_table(index=["scenario", bucket_col], columns="strategy",
                         values="is_bps", observed=True).reset_index()
    piv["saving"] = piv[baseline] - piv[ref]
    g = piv.groupby(bucket_col, observed=True)
    return pd.DataFrame({
        f"{ref} IS": g[ref].mean(), f"{baseline} IS": g[baseline].mean(),
        "Saving (bps)": g["saving"].mean(),
        "SE": g["saving"].std(ddof=1) / np.sqrt(g.size()),
        "n": g.size()})


@torch.no_grad()
def inference_latency(net, obs_dim: int, n: int = 2000) -> dict:
    """Wall-clock time of one routing decision (batch of 1, CPU, single thread)."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    h = net.initial_state(1)
    x = torch.zeros(1, 1, obs_dim)
    for _ in range(50):
        net(x, h)
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        _, _, h = net(x, h)
        ts.append(time.perf_counter() - t0)
    torch.set_num_threads(threads)
    ts = np.asarray(ts) * 1e3
    return {"mean_ms": float(ts.mean()), "p50_ms": float(np.median(ts)),
            "p99_ms": float(np.quantile(ts, 0.99)),
            "params": int(sum(p.numel() for p in net.parameters()))}
