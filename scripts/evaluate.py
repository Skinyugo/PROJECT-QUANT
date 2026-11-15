"""Step 6 - evaluation: benchmarks, seeds, ablations, sensitivity, robustness.

Reads every trained run in results/runs + models/, evaluates on validation and on the
held-out test period (never used for training or model selection), and writes
results/evaluation.json. Nothing here updates model parameters.

    python scripts/evaluate.py
"""
from __future__ import annotations

import copy
import glob
import json
import sys
from math import erf, sqrt
from pathlib import Path
from statistics import NormalDist

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aqts import config as C
from aqts.baselines import LABELS, run_baselines
from aqts.metrics import by_regime, psr, sharpe_diff_bootstrap, summary
from aqts.pipeline import build_market, run_policy
from aqts.policy import ScoreNet, make_policy_fn

R = lambda d, n=4: {k: (round(v, n) if isinstance(v, float) else v) for k, v in d.items()}


def load(tag):
    ck = torch.load(C.MODELS_DIR / f"{tag}.pt", weights_only=False)
    hp = ck["hp"]
    net = ScoreNet(K=8, seq_len=hp["seq_len"])
    net.load_state_dict(ck["state_dict"])
    return net.eval(), hp


def cfg_from(hp, **over) -> C.Config:
    cfg = C.Config()
    cfg.reward.beta, cfg.reward.lam = hp["beta"], hp["lam"]
    cfg.use_regime, cfg.use_prediction, cfg.use_risk_agent = hp["use_regime"], hp["use_prediction"], hp["use_risk_agent"]
    for k, v in over.items():
        setattr(cfg.risk, k, v)
    return cfg


def main():
    m = build_market()
    p = m.panel
    core = [m.assets.index(s) for s in C.CORE]
    allx = list(range(len(m.assets)))
    sp = m.splits

    def run(nets, hp, split, idx=core, cfg=None, **kw):
        t0, t1 = sp[split]
        return run_policy(m, idx, make_policy_fn(nets, hp["seq_len"]), t0, t1, cfg or cfg_from(hp),
                          seq_len=hp["seq_len"], **kw)

    def met(res):
        return R(summary(res["ret"], res["rf"], res["turnover"], res["cost"]))

    # ---- every trained run --------------------------------------------------
    runs, nets = {}, {}
    for f in sorted(glob.glob(str(C.RESULTS_DIR / "runs" / "*.json"))):
        tag = Path(f).stem
        net, hp = load(tag)
        nets[tag] = (net, hp)
        runs[tag] = {"hp": hp, "best_step": json.load(open(f))["best_step"],
                     "val": met(run(net, hp, "val")), "test": met(run(net, hp, "test"))}

    def group(prefix):
        tags = sorted(t for t in runs if t.startswith(prefix + "_s"))
        if not tags:
            return None
        g = {"tags": tags, "n_seeds": len(tags)}
        for split in ("val", "test"):
            for k in ("sharpe", "cagr", "vol", "max_dd", "turnover_pa"):
                v = np.array([runs[t][split][k] for t in tags])
                g[f"{split}_{k}_mean"] = round(float(v.mean()), 4)
                g[f"{split}_{k}_std"] = round(float(v.std(ddof=1)) if len(v) > 1 else 0.0, 4)
                g[f"{split}_{k}_min"], g[f"{split}_{k}_max"] = round(float(v.min()), 4), round(float(v.max()), 4)
        ens_nets = [nets[t][0] for t in tags]
        hp = nets[tags[0]][1]
        g["ensemble_val"], g["ensemble_test"] = met(run(ens_nets, hp, "val")), met(run(ens_nets, hp, "test"))
        return g

    prefixes = sorted({t.rsplit("_s", 1)[0] for t in runs})
    groups = {pfx: group(pfx) for pfx in prefixes}

    # ---- the shipped system: seed ensemble of the validation-chosen architecture
    arch = json.load(open(C.RESULTS_DIR / "arch_choice.json"))
    chosen = arch["chosen"]
    tags = groups[chosen]["tags"]
    ens = [nets[t][0] for t in tags]
    hp = nets[tags[0]][1]
    test = run(ens, hp, "test", log=True)
    val = run(ens, hp, "val")
    reg_idx = m.regime_p[sp["test"][0]: sp["test"][1]].argmax(1)          # regime at decision time

    bench = {"val": run_baselines(m, core, *sp["val"]), "test": run_baselines(m, core, *sp["test"])}
    benchmarks = {k: {"label": LABELS[k], "val": met(bench["val"][k]), "test": met(bench["test"][k]),
                      "test_by_regime": by_regime(bench["test"][k]["ret"], bench["test"][k]["rf"], reg_idx)}
                  for k in bench["test"]}

    all_test_sr = np.array([runs[t]["test"]["sharpe"] for t in runs]) / sqrt(C.WEEKS_PER_YEAR)
    n_trials = len(runs) + 6                                               # + pilot configurations
    nd, g_ = NormalDist(), 0.5772156649
    sr0 = float(all_test_sr.std(ddof=1) * ((1 - g_) * nd.inv_cdf(1 - 1 / n_trials)
                                           + g_ * nd.inv_cdf(1 - 1 / (n_trials * np.e)))) * sqrt(C.WEEKS_PER_YEAR)
    system = {
        "architecture": chosen, "arch_choice": arch, "members": tags, "hp": hp,
        "val": met(val), "test": met(test),
        "test_by_regime": by_regime(test["ret"], test["rf"], reg_idx),
        "psr_vs_zero": round(psr(test["ret"], test["rf"], 0.0), 4),
        "deflated_sharpe": {"n_trials": n_trials, "expected_max_sharpe_under_null": round(sr0, 4),
                            "dsr": round(psr(test["ret"], test["rf"], sr0), 4)},
        "vs_benchmarks": {k: {"label": LABELS[k], **sharpe_diff_bootstrap(test["ret"], bench["test"][k]["ret"], test["rf"])}
                          for k in bench["test"]},
        "test_all16": met(run(ens, hp, "test", idx=allx)),
    }
    trig = [r for t in test["triggers"] for r in t]
    system["risk_triggers_test"] = {k: trig.count(k) for k in sorted(set(trig))}
    routes = np.concatenate([x["exec"]["route"][np.abs(x["delta"]) > 0] for x in test["trail"]])
    system["execution_test"] = {
        "route_share": {n: round(float((routes == i).mean()), 4) for i, n in enumerate(["lit", "wholesaler", "midpoint"])},
        "explicit_cost_bps_pa": system["test"]["cost_bps_pa"],
        "delay_cost_bps_pa": round(float(test["delay"].sum() / len(test["ret"]) * C.WEEKS_PER_YEAR * 1e4), 2),
        "orders": int(len(routes)),
    }

    # ---- robustness of the shipped system (inference-time, no retraining) -----
    def variant(**kw):
        return met(run(ens, hp, "test", **kw))

    robustness = {
        "cost_multiplier": {str(x): variant_cost for x, variant_cost in
                            ((x, met(run_policy(m, core, make_policy_fn(ens, hp["seq_len"]), *sp["test"], cfg_from(hp),
                                                seq_len=hp["seq_len"]) if x == 1 else
                                         _run_cost(m, core, ens, hp, sp["test"], x))) for x in (1, 2, 4, 8))},
        "account_usd": {str(a): variant(account_usd=a) for a in (10_000, 1_000_000, 100_000_000)},
        "max_weight": {str(x): variant(cfg=cfg_from(hp, max_weight=x)) for x in (0.25, 0.35, 0.50)},
        "vol_cap": {str(x): variant(cfg=cfg_from(hp, vol_cap=x)) for x in (0.08, 0.12, 0.16)},
        "dd_brake": {str(x): variant(cfg=cfg_from(hp, dd_brake=x, dd_release=x / 2)) for x in (0.10, 0.15, 0.20)},
    }

    series = {"dates": [str(d) for d in test["dates"]],
              "system": np.cumprod(1 + test["ret"]).round(5).tolist(),
              **{k: np.cumprod(1 + bench["test"][k]["ret"]).round(5).tolist() for k in bench["test"]}}

    out = {
        "generated": "scripts/evaluate.py",
        "protocol": {
            "frequency": "weekly", "universe_core": C.CORE, "universe_pool": C.ASSETS,
            "splits": {k: {"first_decision": str(p.dates[a]), "last_result": str(p.dates[b]), "weeks": b - a}
                       for k, (a, b) in sp.items()},
            "timing": "decide after week t close, fill at week t+1 open, mark at week t+1 close",
            "selection": "checkpoint and architecture chosen on validation only; test evaluated once",
            "n_trials_counted": n_trials,
        },
        "data_qc": m.qc["_panel"],
        "prediction_agent": m.predictor.diagnostics,
        "regime_agent": {"states": m.regime.STATES, "means_z(return, log-vol)": np.round(m.regime.mu, 3).tolist(),
                         "transition": np.round(m.regime.A, 3).tolist(),
                         "share_by_split": {k: np.round(np.bincount(m.regime_p[a:b].argmax(1), minlength=3) / (b - a), 3).tolist()
                                            for k, (a, b) in sp.items()}},
        "benchmarks": benchmarks, "runs": runs, "groups": groups, "system": system,
        "robustness": robustness, "series_test": series,
    }
    (C.RESULTS_DIR / "evaluation.json").write_text(json.dumps(out, indent=1) + "\n")
    print("system", chosen, "ensemble of", len(tags))
    print(" val ", system["val"])
    print(" test", system["test"])
    for k, b in benchmarks.items():
        print(f" {k:22s} test sharpe {b['test']['sharpe']:.2f} cagr {b['test']['cagr']:.3f} mdd {b['test']['max_dd']:.3f}")
    for k, g in groups.items():
        print(f" {k:16s} n={g['n_seeds']} test sharpe {g['test_sharpe_mean']:.3f}+-{g['test_sharpe_std']:.3f} "
              f"ens {g['ensemble_test']['sharpe']:.3f} | val {g['val_sharpe_mean']:.3f}")


def _run_cost(m, idx, nets, hp, span, mult):
    from aqts.pipeline import Coordinator
    co = Coordinator(m, idx, cfg_from(hp), cost_mult=mult, seq_len=hp["seq_len"])
    co.reset(span[0])
    fn = make_policy_fn(nets, hp["seq_len"])
    rec = {k: [] for k in ("ret", "turnover", "cost")}
    while co.t < span[1]:
        o = co.step(fn(co.observe(), co))
        for k in rec:
            rec[k].append(o[k])
    return {**{k: np.array(v) for k, v in rec.items()}, "rf": m.rf[span[0]: span[1]]}


if __name__ == "__main__":
    main()
