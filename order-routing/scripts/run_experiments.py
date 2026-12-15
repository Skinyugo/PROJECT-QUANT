"""End-to-end study: train the agent, run every benchmark, test, and write the report.

    python scripts/run_experiments.py                 # full study (~30-60 min on 4 CPUs)
    python scripts/run_experiments.py --quick         # smoke run (~3 min)
    python scripts/run_experiments.py --no-ablations  # main agent only

Outputs land in results/: report.md, CSV tables, figures/ and models/.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import replace

import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rlsor.agents.baselines import MLSignalRouter, default_baselines  # noqa: E402
from rlsor.agents.ppo import PPOTrainer, RLPolicy, save_policy  # noqa: E402
from rlsor.config import DEFAULT_VENUES, Config  # noqa: E402
from rlsor.env.execution_env import ExecutionEnv  # noqa: E402
from rlsor.evaluation import economics, metrics, plots, stats  # noqa: E402
from rlsor.evaluation.runner import run_all, run_strategy  # noqa: E402
from rlsor.factory import scenarios, train_envs  # noqa: E402

AGENT = "PPO-SOR"


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def train_agent(cfg: Config, val, label: str, recurrent=True, price_taker=False,
                randomization=None, smooth=None):
    tcfg = cfg
    if price_taker:
        tcfg = replace(cfg, market=replace(cfg.market, impact_feedback=False))
    envs = train_envs(tcfg, cfg.train.episodes_per_iter, randomization)
    venv = ExecutionEnv(cfg)  # model selection always on the full-feedback market

    def validate(tr):
        return float(run_strategy(venv, RLPolicy(tr.net), val)["is_bps"].mean())

    log(f"Training {label} ...")
    tr = PPOTrainer(tcfg, envs, recurrent=recurrent, smooth_coef=smooth,
                    log=lambda m: log(f"  [{label}] {m}"))
    net = tr.train(validate)
    hist = pd.DataFrame(tr.history)
    return net, hist, tr.best_val


def attribution(env, net, test, full_mean):
    """Research question 6: cost increase when one decision is replaced by the default."""
    lit_split, one_x, aggressive = len(env.route_names) - 1, 2, 1
    dark = set(range(env.n_lit, env.n_lit + env.n_dark))
    overrides = {
        "Timing & sizing": lambda e, o, a: [one_x, a[1], a[2]],
        "Venue selection": lambda e, o, a: [a[0], lit_split, a[2]],
        "Order type (passive/aggressive)": lambda e, o, a: [a[0], a[1], aggressive],
        "Dark pool access": lambda e, o, a: [a[0], lit_split if a[1] in dark else a[1], a[2]],
    }
    rows = {}
    for name, fn in overrides.items():
        m = run_strategy(env, RLPolicy(net, override=fn), test)["is_bps"].mean()
        rows[name] = {"IS without it (bps)": m, "Cost increase (bps)": m - full_mean}
    return pd.DataFrame(rows).T


def md(df: pd.DataFrame, floatfmt=".2f") -> str:
    return df.to_markdown(floatfmt=floatfmt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--no-ablations", action="store_true")
    ap.add_argument("--iterations", type=int, default=None)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    torch.set_num_threads(min(4, os.cpu_count() or 1))
    cfg = Config.load(args.config)
    n_val, n_regime, per_day = 300, 200, 2
    if args.quick:
        cfg.train.iterations, cfg.train.eval_every = 40, 10
        n_val, n_regime, per_day = 100, 60, 1
    if args.iterations:
        cfg.train.iterations = args.iterations
    out = args.out
    fig_dir, model_dir = os.path.join(out, "figures"), os.path.join(out, "models")
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)
    t_start = time.time()

    # ---------------------------------------------------------------- data
    val = scenarios(cfg, cfg.train.val_period, n=n_val, seed=11)
    test = scenarios(cfg, cfg.train.test_period, per_day=per_day, seed=23)
    if args.quick:
        test = test[::3]
    regimes = ["calm", "normal", "volatile", "stressed", "meme", "flash"]
    regime_sets = {r: scenarios(cfg, cfg.train.test_period, n=n_regime, seed=100 + i,
                                regime_override=r) for i, r in enumerate(regimes)}
    log(f"Validation {len(val)} orders, test {len(test)} orders "
        f"({cfg.train.test_period[0]} .. {cfg.train.test_period[1]})")
    env = ExecutionEnv(cfg)

    # ----------------------------------------------------------- baselines
    log("Fitting supervised ML baseline ...")
    ml = MLSignalRouter.fit(env, scenarios(cfg, cfg.train.train_period, n=400, seed=5))
    log(f"  ML direction accuracy (train): {ml.train_accuracy:.3f}")
    baselines = default_baselines() + [ml]
    val_base = run_all(env, baselines, val).groupby("strategy")["is_bps"].mean()
    best_val_base = float(val_base.min())

    # ---------------------------------------------------------- main agent
    net, hist, best_val = train_agent(cfg, val, AGENT)
    save_policy(net, cfg, os.path.join(model_dir, "ppo_sor.pt"))
    hist.to_csv(os.path.join(out, "training_history.csv"), index=False)
    plots.training_curve(hist, best_val_base, os.path.join(fig_dir, "training_curve.png"))
    agent = RLPolicy(net, AGENT)

    # ---------------------------------------------------------- test period
    log("Evaluating on the test period ...")
    strategies = baselines + [agent]
    res = run_all(env, strategies, test)
    res.to_csv(os.path.join(out, "test_results.csv"), index=False)
    summ = metrics.summary_table(res)
    best_base = summ.drop(index=AGENT)["IS mean"].idxmin()
    comp = stats.paired_comparison(res, AGENT)
    comp_by_regime = stats.paired_comparison(res, AGENT, by="regime")
    dec = metrics.decomposition_table(res)
    plots.strategy_bars(summ, AGENT, os.path.join(fig_dir, "test_is_by_strategy.png"),
                        "Test period 2022 H2 - 2023: mean cost per order")
    plots.decomposition_chart(dec, os.path.join(fig_dir, "cost_decomposition.png"))
    plots.routing_mix(res, [v.name for v in DEFAULT_VENUES], os.path.join(fig_dir, "routing_mix.png"))

    # ------------------------------------------------------ regime stress
    log("Regime stress tests ...")
    reg_rows, reg_frames = [], []
    for r, scs in regime_sets.items():
        d = run_all(env, [s for s in strategies if s.name in (AGENT, best_base, "TWAP", "VWAP")], scs)
        d["regime_set"] = r
        reg_frames.append(d)
        c = stats.paired_comparison(d, AGENT)
        c = c[c["baseline"] == best_base].iloc[0]
        means = d.groupby("strategy")["is_bps"].mean()
        reg_rows.append({"regime": r, f"{AGENT} IS": means[AGENT], f"{best_base} IS": means[best_base],
                         "TWAP IS": means["TWAP"], "saving_bps": c["saving_bps"],
                         "ci_lo": c["ci_lo"], "ci_hi": c["ci_hi"], "p_dm": c["p_dm"]})
    reg = pd.DataFrame(reg_rows).set_index("regime")
    reg["p_holm"] = stats.holm(reg["p_dm"].to_numpy())
    pd.concat(reg_frames).to_csv(os.path.join(out, "regime_results.csv"), index=False)
    plots.regime_chart(reg, AGENT, best_base, os.path.join(fig_dir, "regime_savings.png"))

    # ---------------------------------------------- attribution & capacity
    log("Cost attribution and capacity ...")
    full_mean = float(summ.loc[AGENT, "IS mean"])
    attr = attribution(env, net, test, full_mean)
    plots.attribution_chart(attr, os.path.join(fig_dir, "attribution.png"))
    res["size_bucket"] = metrics.size_bucket(res["pct_adv"])
    res["horizon_bucket"] = metrics.horizon_bucket(res["horizon"])
    cap_size = economics.capacity_curve(res, AGENT, best_base, "size_bucket")
    cap_hor = economics.capacity_curve(res, AGENT, best_base, "horizon_bucket")
    plots.capacity_chart(cap_size, os.path.join(fig_dir, "capacity_size.png"),
                         f"Saving vs {best_base} by order size")
    lat = economics.inference_latency(net, env.obs_dim)
    saving = float(comp.set_index("baseline").loc[best_base, "saving_bps"])
    saving_twap = float(comp.set_index("baseline").loc["TWAP", "saving_bps"])
    dollars = economics.dollar_savings(saving)

    # ------------------------------------------------------------ ablations
    abl = None
    if not args.no_ablations:
        variants = {
            "Feed-forward (no GRU)": dict(recurrent=False),
            "Trained as price-taker": dict(price_taker=True),
            "No randomization / smoothing": dict(randomization=0.0, smooth=0.0),
        }
        rows = {AGENT + " (full)": {"Test IS": full_mean,
                                    "Stressed IS": reg.loc["stressed", f"{AGENT} IS"],
                                    "Flash (OOD) IS": reg.loc["flash", f"{AGENT} IS"]}}
        for name, kw in variants.items():
            n2, _, _ = train_agent(cfg, val, name, **kw)
            p2 = RLPolicy(n2, name)
            rows[name] = {
                "Test IS": run_strategy(env, p2, test)["is_bps"].mean(),
                "Stressed IS": run_strategy(env, p2, regime_sets["stressed"])["is_bps"].mean(),
                "Flash (OOD) IS": run_strategy(env, p2, regime_sets["flash"])["is_bps"].mean(),
            }
        abl = pd.DataFrame(rows).T
        abl.to_csv(os.path.join(out, "ablations.csv"))

    # --------------------------------------------------------------- report
    for name, df in {"summary": summ, "comparison": comp, "comparison_by_regime": comp_by_regime,
                     "decomposition": dec, "regimes": reg, "attribution": attr,
                     "capacity_size": cap_size, "capacity_horizon": cap_hor,
                     "dollar_savings": dollars}.items():
        df.to_csv(os.path.join(out, f"{name}.csv"))
    key = {
        "test_orders": len(test), "best_baseline": best_base,
        "agent_is_bps": full_mean, "best_baseline_is_bps": float(summ.loc[best_base, "IS mean"]),
        "saving_vs_best_bps": saving, "saving_vs_twap_bps": saving_twap,
        "p_holm_vs_best": float(comp.set_index("baseline").loc[best_base, "p_holm"]),
        "agent_fill_rate": float(summ.loc[AGENT, "Fill rate"]),
        "annual_saving_10bn_musd": saving * 1e-4 * 1e10 / 1e6,
        "latency_ms_p99": lat["p99_ms"], "ml_accuracy": ml.train_accuracy,
        "best_val_is_bps": best_val, "runtime_min": (time.time() - t_start) / 60,
    }
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(key, f, indent=2)
    write_report(out, cfg, key, summ, comp, comp_by_regime, dec, reg, attr, cap_size, cap_hor,
                 dollars, lat, abl, best_base)
    log(f"Done in {key['runtime_min']:.1f} min. Report: {os.path.join(out, 'report.md')}")


def write_report(out, cfg, key, summ, comp, comp_reg, dec, reg, attr, cap_size, cap_hor,
                 dollars, lat, abl, best_base):
    sig = "statistically significant" if key["p_holm_vs_best"] < 0.05 else "not statistically significant"
    comp_show = comp[["baseline", "n", "saving_bps", "ci_lo", "ci_hi", "dm_t", "p_dm",
                      "p_holm", "p_wilcoxon", "win_rate"]].set_index("baseline")
    reg_show = comp_reg[comp_reg.baseline == best_base][
        ["regime", "n", "saving_bps", "ci_lo", "ci_hi", "p_holm"]].set_index("regime")
    lines = [
        "# Results: RL smart order routing",
        "",
        f"*Generated by `scripts/run_experiments.py`. Simulated market calibrated to a liquid "
        f"large-cap stock; train {cfg.train.train_period[0]}..{cfg.train.train_period[1]}, "
        f"validation {cfg.train.val_period[0]}..{cfg.train.val_period[1]}, "
        f"test {cfg.train.test_period[0]}..{cfg.train.test_period[1]}.*",
        "",
        "## Headline",
        "",
        f"* On {key['test_orders']} test-period parent orders the PPO router cost "
        f"**{key['agent_is_bps']:.2f} bps** against **{key['best_baseline_is_bps']:.2f} bps** for the "
        f"best benchmark ({best_base}): a saving of **{key['saving_vs_best_bps']:.2f} bps** "
        f"({sig}, Holm-adjusted p = {key['p_holm_vs_best']:.3g}).",
        f"* Saving against TWAP: **{key['saving_vs_twap_bps']:.2f} bps**.",
        f"* Fill rate {100 * key['agent_fill_rate']:.1f}%. For a $10bn portfolio with 100% turnover "
        f"the saving vs the best benchmark is worth about **${key['annual_saving_10bn_musd']:.1f}m a year**.",
        f"* One routing decision takes {lat['mean_ms']:.2f} ms on average "
        f"(p99 {lat['p99_ms']:.2f} ms) on one CPU core; the network has {lat['params']:,} parameters.",
        "",
        "## 1. Cost by strategy (test period)",
        "",
        "![](figures/test_is_by_strategy.png)",
        "",
        md(summ),
        "",
        "Risk-adj = mean + 0.5 x std. CVaR95 = mean of the worst 5% of orders.",
        "",
        "## 2. Statistical tests (RQ5)",
        "",
        "Saving = baseline IS minus agent IS on the same order (positive = agent cheaper). "
        "Confidence intervals from the stationary block bootstrap; `dm_t`/`p_dm` from a "
        "Diebold-Mariano test with Newey-West standard errors; `p_holm` adjusts for "
        "multiple comparisons.",
        "",
        md(comp_show, ".3g"),
        "",
        f"By calendar regime, against {best_base}:",
        "",
        md(reg_show, ".3g"),
        "",
        "## 3. Where the cost comes from",
        "",
        "![](figures/cost_decomposition.png)",
        "",
        md(dec),
        "",
        "![](figures/routing_mix.png)",
        "",
        "## 4. Robustness across regimes (RQ3, RQ4)",
        "",
        "Each row re-runs the same test dates with every day forced into one regime. "
        "`flash` lies outside every parameter range seen in training.",
        "",
        "![](figures/regime_savings.png)",
        "",
        md(reg, ".3g"),
        "",
    ]
    if abl is not None:
        lines += ["### Ablations (RQ2, RQ3, RQ4)", "",
                  "Each variant is trained from scratch with the same budget and evaluated on the "
                  "full-feedback market. One seed per variant, so small differences are not conclusive.",
                  "", md(abl), ""]
    lines += [
        "## 5. What each decision is worth (RQ6)",
        "",
        "The trained policy is re-run with one decision replaced by a default "
        "(1x neutral size, spray all lit venues, aggressive orders, no dark pools).",
        "",
        "![](figures/attribution.png)",
        "",
        md(attr),
        "",
        "## 6. Capacity and scale (RQ7)",
        "",
        "![](figures/capacity_size.png)",
        "",
        md(cap_size),
        "",
        md(cap_hor),
        "",
        "## 7. Economic significance",
        "",
        md(dollars.set_index(["AUM ($bn)", "Annual turnover"]), ".1f"),
        "",
        "## 8. Training",
        "",
        "![](figures/training_curve.png)",
        "",
        "## Caveats",
        "",
        "* All results come from a simulator. It is calibrated to published stylised facts, "
        "not to a licensed order-book feed; `rlsor/data/calibration.py` fits it to LOBSTER data "
        "when available. Live performance can differ (proposal section 1.7).",
        "* Strategies share exogenous randomness per order (common random numbers), so paired "
        "differences are much more precise than the raw cost standard deviations suggest.",
    ]
    with open(os.path.join(out, "report.md"), "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
