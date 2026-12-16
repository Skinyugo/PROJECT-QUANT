"""Report figures (matplotlib, PNG). The RL agent is the one highlighted series;
baselines are drawn in neutral grey so the comparison reads at a glance."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

FOCUS = "#2a78d6"
GREY = "#a8a7a2"
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e6e5e0"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]


def _style(ax, title=None, xlabel=None, ylabel=None):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, loc="left", color=INK, fontsize=11, fontweight="bold")
    if xlabel:
        ax.set_xlabel(xlabel, color=INK2, fontsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK2, fontsize=9)


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def training_curve(history: pd.DataFrame, baseline_val: float, path: str):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    h = history
    roll = h["train_is_bps"].rolling(20, min_periods=1).mean()
    ax.plot(h["iter"], roll, color=GREY, lw=2, label="Training batch IS (20-iter mean)")
    v = h.dropna(subset=["val_is_bps"]) if "val_is_bps" in h else h.iloc[:0]
    ax.plot(v["iter"], v["val_is_bps"], color=FOCUS, lw=2, marker="o", ms=5,
            label="Validation IS (2022 H1)")
    ax.axhline(baseline_val, color=INK2, lw=1, ls="--")
    ax.text(h["iter"].max(), baseline_val, " best baseline", va="bottom", ha="right",
            color=INK2, fontsize=8)
    _style(ax, "PPO training progress", "Iteration", "Implementation shortfall (bps)")
    ax.legend(frameon=False, fontsize=8)
    _save(fig, path)


def strategy_bars(summary: pd.DataFrame, focus: str, path: str, title: str):
    s = summary.sort_values("IS mean")
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(s) + 1.2))
    colors = [FOCUS if i == focus else GREY for i in s.index]
    ax.barh(s.index, s["IS mean"], color=colors, height=0.6, edgecolor="white", linewidth=2)
    for y, (val, sd, n) in enumerate(zip(s["IS mean"], s["IS std"], s["n"])):
        se = sd / np.sqrt(n)
        ax.errorbar(val, y, xerr=1.96 * se, color=INK2, capsize=3, lw=1)
        ax.text(val + 1.96 * se + 0.3, y, f"{val:.1f}", va="center", color=INK, fontsize=9)
    ax.invert_yaxis()
    _style(ax, title, "Mean implementation shortfall, bps (95% CI)")
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.yaxis.grid(False)
    _save(fig, path)


def regime_chart(by_regime: pd.DataFrame, focus: str, best_base: str, path: str):
    """Savings of the agent vs the best baseline in each regime (bars with CI)."""
    d = by_regime
    fig, ax = plt.subplots(figsize=(7, 3.6))
    x = np.arange(len(d))
    ax.bar(x, d["saving_bps"], color=FOCUS, width=0.55, edgecolor="white", linewidth=2)
    ax.errorbar(x, d["saving_bps"], yerr=[d["saving_bps"] - d["ci_lo"], d["ci_hi"] - d["saving_bps"]],
                fmt="none", color=INK2, capsize=3, lw=1)
    ax.axhline(0, color=INK2, lw=1)
    ax.set_xticks(x, d.index)
    _style(ax, f"Saving vs {best_base} by market regime", None,
           "bps saved (positive = agent cheaper)")
    _save(fig, path)


def decomposition_chart(dec: pd.DataFrame, path: str):
    comps = [c for c in dec.columns if c != "Total IS"]
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(dec) + 1.8))
    y = np.arange(len(dec))
    pos = np.zeros(len(dec))
    neg = np.zeros(len(dec))
    for i, c in enumerate(comps):
        vals = dec[c].to_numpy()
        left = np.where(vals >= 0, pos, neg)
        ax.barh(y, vals, left=left, color=SERIES[i % len(SERIES)], height=0.6,
                edgecolor="white", linewidth=1.5, label=c)
        pos += np.clip(vals, 0, None)
        neg += np.clip(vals, None, 0)
    ax.scatter(dec["Total IS"], y, color=INK, marker="D", s=22, zorder=5, label="Total IS")
    ax.set_yticks(y, dec.index)
    ax.invert_yaxis()
    ax.set_xlim(min(0, neg.min()) * 1.1, max(pos.max(), dec["Total IS"].max()) * 1.06)
    ax.axvline(0, color=INK2, lw=1)
    _style(ax, "Where the cost comes from", "bps of arrival notional")
    ax.yaxis.grid(False)
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.legend(frameon=False, fontsize=7.5, ncol=3, loc="upper center",
              bbox_to_anchor=(0.5, -0.18))
    _save(fig, path)


def capacity_chart(cap: pd.DataFrame, path: str, title: str):
    fig, ax = plt.subplots(figsize=(7, 3.4))
    x = np.arange(len(cap))
    ax.bar(x, cap["Saving (bps)"], color=FOCUS, width=0.55, edgecolor="white", linewidth=2)
    ax.errorbar(x, cap["Saving (bps)"], yerr=1.96 * cap["SE"], fmt="none", color=INK2,
                capsize=3, lw=1)
    ax.axhline(0, color=INK2, lw=1)
    ax.set_xticks(x, [str(i) for i in cap.index])
    _style(ax, title, None, "bps saved vs best baseline")
    _save(fig, path)


def attribution_chart(attr: pd.DataFrame, path: str):
    a = attr.sort_values("Cost increase (bps)")
    fig, ax = plt.subplots(figsize=(7, 0.5 * len(a) + 1.2))
    ax.barh(a.index, a["Cost increase (bps)"], color=FOCUS, height=0.55,
            edgecolor="white", linewidth=2)
    for y, v in enumerate(a["Cost increase (bps)"]):
        ax.text(v + (0.1 if v >= 0 else -0.1), y, f"{v:+.2f}", va="center",
                ha="left" if v >= 0 else "right", color=INK, fontsize=9)
    ax.axvline(0, color=INK2, lw=1)
    _style(ax, "What each decision is worth", "Cost increase when the decision is taken away (bps)")
    ax.yaxis.grid(False)
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    _save(fig, path)


def routing_mix(df: pd.DataFrame, venues, path: str):
    cols = [f"venue_{v}" for v in venues]
    mix = df.groupby("strategy")[cols].mean() * 100
    mix.columns = list(venues)
    mix = mix.loc[mix.index.sort_values()]
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(mix) + 1.8))
    left = np.zeros(len(mix))
    for i, v in enumerate(venues):
        ax.barh(mix.index, mix[v], left=left, color=SERIES[i], height=0.6,
                edgecolor="white", linewidth=1.5, label=v)
        left += mix[v].to_numpy()
    ax.invert_yaxis()
    _style(ax, "Where shares were executed", "% of executed shares")
    ax.yaxis.grid(False)
    ax.legend(frameon=False, fontsize=8, ncol=len(venues), loc="upper center",
              bbox_to_anchor=(0.5, -0.2))
    _save(fig, path)
