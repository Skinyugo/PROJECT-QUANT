"""Run the trained RL order router and the benchmarks on simulated orders, offline.

One order (tables + a six-panel chart):
    python simulate.py
    python simulate.py --regime volatile --side sell --size 8 --horizon 90 --seed 7

Many random orders (average costs with 95% intervals):
    python simulate.py --batch 300
    python simulate.py --batch 300 --regime stressed

Everything is written to output/<run name>/ and summarised in the terminal.
No internet connection is used.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from rlsor.agents.baselines import MLSignalRouter, default_baselines  # noqa: E402
from rlsor.agents.ppo import RLPolicy, load_policy  # noqa: E402
from rlsor.config import REGIMES, Config  # noqa: E402
from rlsor.env.execution_env import OBS_DIM, ExecutionEnv  # noqa: E402
from rlsor.factory import scenarios  # noqa: E402
from rlsor.market.calendar import Scenario, expected_volume  # noqa: E402
from rlsor.market.simulator import AGGRESSIVE, SPLIT_LIT  # noqa: E402

AGENT = "PPO-SOR"
MODEL = os.path.join(ROOT, "results", "models", "ppo_sor.pt")
ML_WEIGHTS = os.path.join(ROOT, "results", "models", "ml_signal.json")
LABEL = {"PPO-SOR": "RL router (PPO)", "TWAP": "TWAP", "VWAP": "VWAP", "POV": "POV",
         "AC(kT=1.5)": "Almgren-Chriss", "HeuristicSOR": "Rule-based router",
         "MLSignal": "ML signal router"}
COMPARE_CHOICES = {"twap": "TWAP", "vwap": "VWAP", "pov": "POV", "ac": "AC(kT=1.5)",
                   "heuristic": "HeuristicSOR", "ml": "MLSignal"}
VENUES = ["NYSE", "NASDAQ", "CBOE", "DARK_A", "DARK_B"]
ROUTES = VENUES + ["ALL_LIT"]
COMPONENTS = [("spread_bps", "Crossing the spread"), ("fees_bps", "Fees minus rebates"),
              ("timing_bps", "Market drift while waiting"), ("transient_bps", "Temporary impact"),
              ("permanent_bps", "Permanent impact"), ("strategic_bps", "Traders front-running"),
              ("info_bps", "Informed dark-pool flow"), ("opportunity_bps", "Unfilled penalty")]
# Validated categorical palette (slot order is fixed).
ACC, CMP, OTHER = "#257de0", "#f47230", "#c4c3bd"
VENUE_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]


class RecordingPolicy(RLPolicy):
    """Greedy PPO policy that also keeps the action probabilities of each decision."""

    @torch.no_grad()
    def act(self, env, obs):
        logits, _, self.h = self.net(torch.from_numpy(obs).view(1, 1, -1), self.h)
        self.probs = [torch.softmax(l[0, 0], -1).numpy() for l in logits]
        self.action = [int(p.argmax()) for p in self.probs]
        return env.decode(self.action)


def load_ml(cfg) -> MLSignalRouter:
    if os.path.exists(ML_WEIGHTS):
        with open(ML_WEIGHTS) as f:
            return MLSignalRouter(np.asarray(json.load(f)["weights"]))
    print("Fitting the ML signal benchmark (first run only) ...")
    ml = MLSignalRouter.fit(ExecutionEnv(cfg), scenarios(cfg, cfg.train.train_period, n=400, seed=5))
    with open(ML_WEIGHTS, "w") as f:
        json.dump({"weights": [float(x) for x in ml.w], "train_accuracy": ml.train_accuracy}, f, indent=1)
    return ml


def strategies(cfg, model=MODEL):
    if not os.path.exists(model):
        sys.exit(f"Trained model not found at {model}. Run: python scripts/run_experiments.py")
    agent = RecordingPolicy(load_policy(model, OBS_DIM), name=AGENT)
    return [agent] + default_baselines() + [load_ml(cfg)]


def run_order(env: ExecutionEnv, strat, sc: Scenario):
    """Run one parent order; return the summary and a per-step table."""
    obs = env.reset(sc)
    strat.reset(env)
    captured = []
    sim_step = env.sim.step

    def capture(qty, route, style, force_complete=False):
        res = sim_step(qty, route, style, force_complete)
        captured.append(res)
        return res

    env.sim.step = capture
    dt = sc.horizon / env.n_steps
    rows, done = [], False
    while not done:
        t, left, regime = env.t, env.R, env.sim.regime.name
        order = strat.act(env, obs)
        obs, _, done, info = env.step_order(*order)
        res, (_, qty, filled, route, style, mid) = captured[-1], env.log.path[-1]
        last = t == env.n_steps - 1
        row = {"strategy": strat.name, "step": t + 1, "minute": round(t * dt, 2), "regime": regime,
               "mid_price": mid, "mid_after": res.mid_after,
               "left_before_pct": 100 * left / env.X, "shares_sent": qty, "shares_filled": filled,
               "venue": "ALL_LIT (deadline sweep)" if last else ROUTES[route if route != SPLIT_LIT else -1],
               "style": "sweep" if last else ("aggressive" if style == AGGRESSIVE else "passive"),
               "market_volume": res.market_volume}
        for v in VENUES:
            row[f"filled_{v}"] = res.venue_fills.get(v, 0.0)
        if strat.name == AGENT:
            a, p = strat.action, strat.probs
            row["size_multiple"] = env.size_mults[a[0]]
            row["confidence_venue"] = float(p[1][a[1]])
            row["confidence_style"] = float(p[2][a[2]])
        rows.append(row)
    return info["summary"], pd.DataFrame(rows)


# ---------------------------------------------------------------- one order
def single(args, cfg):
    regime = args.regime if args.regime in REGIMES else "normal"
    start = min(args.start, max(0.0, 1 - args.horizon / cfg.market.session_minutes))
    sc = Scenario(pd.Timestamp("2023-06-01"), REGIMES[regime], 1 if args.side == "buy" else -1,
                  args.size / 100, float(args.horizon), start, args.seed)
    env = ExecutionEnv(cfg)
    compare = COMPARE_CHOICES[args.compare]
    out = args.out or os.path.join(ROOT, "output", f"order_{regime}_{args.side}_{args.size:g}pct_"
                                   f"{args.horizon:g}min_seed{args.seed}")
    os.makedirs(out, exist_ok=True)

    summaries, steps = {}, []
    for s in strategies(cfg, args.model):
        summ, st = run_order(env, s, sc)
        summaries[s.name] = summ
        steps.append(st)
    steps = pd.concat(steps, ignore_index=True)
    X, S0 = sc.pct_adv * cfg.market.adv, cfg.market.price0
    notional = X * S0

    tab = pd.DataFrame({LABEL[n]: {
        "Cost (bps)": s["is_bps"], "Cost ($)": s["is_bps"] * 1e-4 * notional,
        "Filled %": 100 * s["fill_rate"], "Passive %": 100 * s["passive_frac"],
        "Dark %": 100 * s["dark_frac"], "vs market VWAP (bps)": s["vwap_slippage_bps"]}
        for n, s in summaries.items()}).T.sort_values("Cost (bps)")
    detail = pd.DataFrame(summaries).T.drop(columns=["regime", "date"], errors="ignore")
    detail.index = [LABEL[n] for n in detail.index]
    detail.index.name = "strategy"
    detail.to_csv(os.path.join(out, "summary.csv"))
    steps.to_csv(os.path.join(out, "steps.csv"), index=False)
    dashboard(summaries, steps, sc, compare, cfg, os.path.join(out, "simulation.png"))

    exp_vol = expected_volume(start, args.horizon, cfg.market.session_minutes, cfg.market.adv,
                              REGIMES[regime].volume_mult)
    a, c = summaries[AGENT]["is_bps"], summaries[compare]["is_bps"]
    print(f"\n{args.side.title()} {X:,.0f} shares (${notional:,.0f}) over {args.horizon:g} min, "
          f"{regime} market, scenario {args.seed}. Order = {100 * X / exp_vol:.0f}% of expected volume.\n")
    if X / exp_vol > cfg.task.max_participation:
        print(f"Warning: this order needs {100 * X / exp_vol:.0f}% of the volume expected in the window, above "
              f"the {100 * cfg.task.max_participation:.0f}% the router was trained on. Expect large costs and "
              "unfilled shares for every strategy; try a smaller size or a longer horizon.\n")
    print(tab.round(2).to_string())
    verdict = "saved" if c >= a else "cost an extra"
    print(f"\nRL router {verdict} {abs(c - a):.2f} bps (${abs(c - a) * 1e-4 * notional:,.0f}) "
          f"versus {LABEL[compare]} on this order.")
    print("Single orders are noisy: use --batch for averages.")
    agent_steps = steps[steps.strategy == AGENT][["step", "minute", "left_before_pct", "size_multiple",
                                                  "venue", "style", "confidence_venue", "shares_filled"]]
    print("\nRL router decisions:\n" + agent_steps.round(2).to_string(index=False))
    print(f"\nWrote {out}{os.sep}: summary.csv, steps.csv, simulation.png")


def dashboard(summaries, steps, sc, compare, cfg, path):
    names = list(summaries)
    dt = sc.horizon / cfg.task.n_steps
    X = sc.pct_adv * cfg.market.adv
    fig, axes = plt.subplots(3, 2, figsize=(14, 13.5))
    fig.suptitle(f"{'Buy' if sc.side > 0 else 'Sell'} {sc.pct_adv:.1%} of daily volume over "
                 f"{sc.horizon:g} min, {sc.regime.name} market (scenario {sc.seed})",
                 fontsize=14, fontweight="bold", x=0.02, ha="left")
    colour = lambda n: ACC if n == AGENT else CMP if n == compare else OTHER  # noqa: E731
    order = sorted(names, key=lambda n: (n == AGENT, n == compare))  # highlighted lines on top

    ax = axes[0, 0]
    for n in order:
        st = steps[steps.strategy == n]
        x = np.r_[0, (st.step.values) * dt]
        y = np.r_[0, 100 * st.shares_filled.cumsum().values / X]
        ax.plot(x, y, color=colour(n), lw=2.5 if n == AGENT else 2 if n == compare else 1.2,
                label=LABEL[n] if n in (AGENT, compare) else None)
    ax.plot([], [], color=OTHER, lw=1.2, label="Other benchmarks")
    ax.set(title="How fast each strategy traded", xlabel="Minutes", ylabel="% of order filled", ylim=(0, 102))
    ax.legend(frameon=False, loc="upper left")

    ax = axes[0, 1]
    for n in (compare, AGENT):
        st = steps[steps.strategy == n]
        x = np.r_[st.minute.values, sc.horizon]
        p = np.r_[st.mid_price.values, st.mid_after.values[-1]]
        ax.plot(x, (p / p[0] - 1) * 1e4, color=colour(n), lw=2.5 if n == AGENT else 2, label=f"While {LABEL[n]} trades")
    ax.axhline(0, color="#8f8e8a", lw=0.8)
    ax.set(title="Mid price vs arrival (same market noise)", xlabel="Minutes", ylabel="bps")
    ax.legend(frameon=False, loc="best")

    ax = axes[1, 0]
    st = steps[steps.strategy == AGENT]
    bottom = np.zeros(len(st))
    for v, c in zip(VENUES, VENUE_COLORS):
        q = st[f"filled_{v}"].values
        ax.bar(st.minute.values + dt / 2, q, width=dt * 0.8, bottom=bottom, color=c, label=v,
               edgecolor="white", linewidth=0.8)
        bottom += q
    ax.set(title="RL router: shares filled per step, by venue", xlabel="Minutes", ylabel="Shares",
           ylim=(0, max(bottom.max(), 1) * 1.25))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.legend(frameon=False, ncol=5, fontsize=9, loc="upper left")

    ax = axes[1, 1]
    y = np.arange(len(COMPONENTS))
    a = [summaries[AGENT][k] for k, _ in COMPONENTS]
    b = [summaries[compare][k] for k, _ in COMPONENTS]
    ax.barh(y - 0.2, a, height=0.38, color=ACC, label=LABEL[AGENT])
    ax.barh(y + 0.2, b, height=0.38, color=CMP, label=LABEL[compare])
    ax.set_yticks(y, [lbl for _, lbl in COMPONENTS])
    ax.invert_yaxis()
    ax.axvline(0, color="#8f8e8a", lw=0.8)
    ax.set(title="Where the cost comes from (bps; negative = gain)", xlabel="bps")
    ax.legend(frameon=False, loc="lower right")

    ax = axes[2, 0]
    left = np.zeros(len(names))
    for v, c in zip(VENUES, VENUE_COLORS):
        f = np.array([100 * summaries[n][f"venue_{v}"] for n in names])
        ax.barh(range(len(names)), f, left=left, color=c, label=v, edgecolor="white", linewidth=1)
        left += f
    ax.set_yticks(range(len(names)), [LABEL[n] for n in names])
    ax.invert_yaxis()
    ax.set(title="Where the shares were filled", xlabel="% of executed shares", xlim=(0, 100))
    ax.legend(frameon=False, ncol=5, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.12))

    ax = axes[2, 1]
    srt = sorted(names, key=lambda n: summaries[n]["is_bps"])
    vals = [summaries[n]["is_bps"] for n in srt]
    ax.barh(range(len(srt)), vals, color=[colour(n) for n in srt])
    for i, v in enumerate(vals):
        ax.text(v, i, f" {v:.1f}", va="center", ha="left" if v >= 0 else "right", fontsize=9)
    ax.set_yticks(range(len(srt)), [LABEL[n] for n in srt])
    ax.invert_yaxis()
    ax.axvline(0, color="#8f8e8a", lw=0.8)
    ax.set(title="Total cost (implementation shortfall, bps; lower is better)", xlabel="bps")

    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x" if ax in (axes[1, 1], axes[2, 0], axes[2, 1]) else "y", color="#ecebe7", lw=0.8)
        ax.set_axisbelow(True)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------- many orders
def batch(args, cfg):
    regime = None if args.regime == "calendar" else args.regime
    scs = scenarios(cfg, cfg.train.test_period, n=args.batch, seed=args.seed, regime_override=regime)
    env = ExecutionEnv(cfg)
    strats = strategies(cfg, args.model)
    compare = COMPARE_CHOICES[args.compare]
    out = args.out or os.path.join(ROOT, "output", f"batch_{args.regime}_{args.batch}orders_seed{args.seed}")
    os.makedirs(out, exist_ok=True)
    rows, t0 = [], time.time()
    for i, sc in enumerate(scs, 1):
        for s in strats:
            obs, done = env.reset(sc), False
            s.reset(env)
            while not done:
                obs, _, done, info = env.step_order(*s.act(env, obs))
            summ = info["summary"]
            rows.append({"order": i, "strategy": s.name, "regime": sc.regime_name, "side": sc.side,
                         "pct_adv": sc.pct_adv, "horizon_min": sc.horizon, "is_bps": summ["is_bps"],
                         "fill_rate": summ["fill_rate"]})
        if i % 25 == 0 or i == len(scs):
            print(f"  {i}/{len(scs)} orders  [{time.time() - t0:.0f}s]", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "orders.csv"), index=False)

    piv = df.pivot(index="order", columns="strategy", values="is_bps")
    n = len(piv)
    summ = pd.DataFrame({"mean_bps": piv.mean(), "ci95_bps": 1.96 * piv.std(ddof=1) / math.sqrt(n),
                         "median_bps": piv.median(), "std_bps": piv.std(ddof=1)})
    diff = piv.sub(piv[AGENT], axis=0)          # positive = RL router cheaper
    summ["saving_vs_this_bps"] = diff.mean()
    summ["rl_cheaper_on_%"] = 100 * (diff > 0).mean()
    summ = summ.sort_values("mean_bps")
    summ.index = [LABEL[s] for s in summ.index]
    summ.to_csv(os.path.join(out, "summary.csv"))

    fig, ax = plt.subplots(figsize=(9, 4.6))
    for i, (name, r) in enumerate(summ.iterrows()):
        c = ACC if name == LABEL[AGENT] else "#8f8e8a"
        ax.plot([r.mean_bps - r.ci95_bps, r.mean_bps + r.ci95_bps], [i, i], color=c, lw=2, solid_capstyle="round")
        ax.plot(r.mean_bps, i, "o", color=c, ms=8, mec="white", mew=1.5)
        ax.text(r.mean_bps + r.ci95_bps, i, f"  {r.mean_bps:.1f}", va="center", fontsize=9)
    ax.set_yticks(range(len(summ)), summ.index)
    ax.invert_yaxis()
    ax.set(xlabel="Mean cost per order (bps), with 95% interval",
           title=f"{n} random orders, {args.regime} markets", )
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color="#ecebe7")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "batch.png"), dpi=130)
    plt.close(fig)

    d = diff[compare]
    lo, hi = d.mean() - 1.96 * d.std(ddof=1) / math.sqrt(n), d.mean() + 1.96 * d.std(ddof=1) / math.sqrt(n)
    print("\n" + summ.round(2).to_string())
    print(f"\nRL router vs {LABEL[compare]}: saving {d.mean():.2f} bps per order "
          f"(95% CI {lo:.2f} to {hi:.2f}), cheaper on {100 * (d > 0).mean():.0f}% of {n} orders.")
    print(f"\nWrote {out}{os.sep}: orders.csv, summary.csv, batch.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--regime", default=None,
                    choices=list(REGIMES) + ["calendar"],
                    help="market conditions (default: normal for one order; calendar = the "
                         "2022-23 test-period mix, for --batch)")
    ap.add_argument("--side", choices=["buy", "sell"], default="buy")
    ap.add_argument("--size", type=float, default=3.0, help="order size, %% of daily volume (1-20)")
    ap.add_argument("--horizon", type=float, default=120, help="minutes to complete (5-240)")
    ap.add_argument("--start", type=float, default=0.2, help="start time as a fraction of the day (0-1)")
    ap.add_argument("--seed", type=int, default=2024, help="market scenario number")
    ap.add_argument("--compare", choices=list(COMPARE_CHOICES), default="vwap",
                    help="benchmark to compare against")
    ap.add_argument("--batch", type=int, default=0, help="run this many random orders instead of one")
    ap.add_argument("--out", default=None, help="output folder")
    ap.add_argument("--model", default=MODEL, help="trained model file (default: the study's model)")
    args = ap.parse_args()
    torch.set_num_threads(1)
    cfg = Config()
    if args.batch > 0:
        args.regime = args.regime or "calendar"
        batch(args, cfg)
    else:
        args.regime = args.regime or "normal"
        if not 1 <= args.size <= 20 or not 5 <= args.horizon <= 240:
            print("Note: size or horizon is outside the range the router was trained on (1-20% ADV, 5-240 min).")
        single(args, cfg)


if __name__ == "__main__":
    main()
