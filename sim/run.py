"""Run the offline simulation end to end and write results/sim/.

    python -m sim.run

Uses only data/raw/*.csv and results/evaluation.json from this repository: no network calls,
no API keys, no third-party services. Everything is chosen on training/validation weeks; the test
period (2020-01 to 2026-11) is only reported.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .agents import Coordinator, PredictionAgent, RegimeAgent
from .benchmarks import LABELS, strategies
from .costs import make_cost
from .data import CORE, ROOT, load_panel
from .engine import State, metrics, run, summary

OUT = ROOT / "results" / "sim"
TILTS = (0.25, 0.5, 1.0)


def by_regime(res: dict, states: np.ndarray, names: list[str]) -> dict:
    out = {}
    for k, n in enumerate(names):
        m = states == k
        if m.sum() > 2:
            ex = res["ret"][m] - res["rf"][m]
            out[n] = {"weeks": int(m.sum()), "sharpe": round(float(ex.mean() / ex.std(ddof=1) * np.sqrt(52)), 3),
                      "mean_weekly_return": round(float(res["ret"][m].mean()), 5)}
    return out


def main() -> dict:
    p = load_panel()
    cost = make_cost(p)
    core = p.idx(CORE)
    sp = p.splits
    committed = json.loads((ROOT / "results" / "evaluation.json").read_text())
    regime = RegimeAgent(p, sp["train"])
    pred = PredictionAgent(p, core, sp)

    def coord(t0, **kw):
        return Coordinator(p, core, t0, predictor=pred, regime=regime, **kw)

    # the tilt strength is chosen on validation only
    val_sharpe = {}
    for k in TILTS:
        c = coord(sp["val"][0], tilt=k)
        val_sharpe[k] = metrics(run(p, core, c, *sp["val"], cost))["sharpe"]
    tilt = max(val_sharpe, key=val_sharpe.get)

    names = {"agents_pred": "Rebuilt agents with prediction tilt",
             "agents_only": "Rebuilt agents, equal-weight proposal",
             "pred_no_risk": "Prediction tilt without the Risk Agent"}
    results, logs, raw = {}, {}, {}
    for split in ("val", "test"):
        t0, t1 = sp[split]
        results[split] = {}
        runs = {"agents_pred": coord(t0, tilt=tilt), "agents_only": coord(t0),
                "pred_no_risk": coord(t0, tilt=tilt, use_risk=False)}
        for k, c in runs.items():
            res = run(p, core, c, t0, t1, cost)
            results[split][k] = metrics(res)
            logs[(split, k)], raw[(split, k)] = c, res
        for k, dec in strategies(p, t0).items():
            res = run(p, core, dec, t0, t1, cost)
            results[split][k] = metrics(res)
            raw[(split, k)] = res

    # the shipped RL system, replayed from its committed weekly test results
    t0, t1 = sp["test"]
    cum = np.array(committed["series_test"]["system"])
    rl = {"ret": cum / np.r_[1.0, cum[:-1]] - 1, "rf": p.rf[t0:t1]}
    sysm = committed["system"]
    results["test"]["shipped_rl"] = {**summary(rl["ret"], rl["rf"], [0.0], [0.0]),
                                     "turnover_pa": sysm["test"]["turnover_pa"], "cost_bps_pa": sysm["test"]["cost_bps_pa"]}
    results["val"]["shipped_rl"] = sysm["val"]
    raw[("test", "shipped_rl")] = rl
    names["shipped_rl"] = "Shipped PPO-LSTM system (committed results, replayed)"
    names.update(LABELS)

    # how close the rebuild is to the committed numbers
    check = {}
    for k in list(LABELS) + ["agents_only"]:
        for split in ("val", "test"):
            a, b = results[split][k], committed["benchmarks"][k][split]
            check[f"{k}/{split}"] = {m: [a[m], b[m]] for m in ("sharpe", "cagr", "max_dd", "turnover_pa")}

    states = np.nanargmax(regime.prob[t0:t1], 1)
    regimes = {k: by_regime(raw[("test", k)], states, regime.STATES)
               for k in ("shipped_rl", "agents_pred", "agents_only", "buy_hold_spy", "equal_weight_hold")}
    triggers = {}
    for k in ("agents_pred", "agents_only"):
        fired = [f for e in logs[("test", k)].log for f in e["triggers"]]
        triggers[k] = {f: fired.count(f) for f in sorted(set(fired))}

    # paper trading: the decision after the latest close in the data, for the following week
    c = logs[("test", "agents_pred")]
    res = raw[("test", "agents_pred")]
    st: State = res["state"]
    T = p.T - 1
    c.t0 = -1                                            # continue the same run, do not reset
    target = c(T, st)
    w_next = target if target is not None else st.w
    latest = c.log[-1]
    paper = {"decision_after_close": str(p.dates[T].date()),
             "regime_probabilities": dict(zip(regime.STATES, np.round(regime.prob[T], 3).tolist())),
             "prediction_scores": dict(zip(CORE, np.round(pred.score(T), 3).tolist())),
             "target_weights": dict(zip(CORE, np.round(w_next, 4).tolist())),
             "cash": round(float(1 - w_next.sum()), 4), "risk_triggers": latest["triggers"],
             "order_sent": latest["traded"], "account_value_if_10000_at_test_start": round(10_000 * st.equity[-1], 2)}

    curves = {"dates": [str(d.date()) for d in p.dates[t0 + 1: t1 + 1]],
              **{k: np.round(np.cumprod(1 + raw[("test", k)]["ret"]), 5).tolist()
                 for k in ("shipped_rl", "agents_pred", "agents_only", "buy_hold_spy", "equal_weight_hold")}}

    out = {"generated_by": "python -m sim.run", "offline": True,
           "data": {"weeks": p.T, "start": str(p.dates[0].date()), "end": str(p.dates[-1].date()),
                    "assets_available": p.assets, "assets_missing_from_repo": p.missing, "core": CORE,
                    "splits": {k: {"first_decision": str(p.dates[a].date()), "last_result": str(p.dates[b].date()),
                                   "weeks": b - a} for k, (a, b) in sp.items()}},
           "names": names, "tilt": {"chosen": tilt, "val_sharpe": {str(k): v for k, v in val_sharpe.items()}},
           "results": results, "check_vs_committed": check,
           "regime_agent": {"means_z(return, log-vol)": np.round(regime.mu, 3).tolist(),
                            "transition": np.round(regime.A, 3).tolist(),
                            "share_by_split": {k: np.round(np.bincount(np.nanargmax(regime.prob[a:b], 1), minlength=3)
                                                           / (b - a), 3).tolist() for k, (a, b) in sp.items()}},
           "prediction_agent": pred.diagnostics, "test_by_regime": regimes, "risk_triggers_test_weeks": triggers,
           "paper_trading_next_week": paper, "curves_test": curves}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "simulation.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


def _print(out: dict) -> None:
    r, n = out["results"]["test"], out["names"]
    print(f"TEST {out['data']['splits']['test']['first_decision']} -> {out['data']['splits']['test']['last_result']}"
          f" ({out['data']['splits']['test']['weeks']} weeks)")
    print(f"{'strategy':58s} {'ret/yr':>7s} {'vol':>6s} {'sharpe':>6s} {'maxDD':>7s} {'turn/yr':>7s}")
    for k, m in sorted(r.items(), key=lambda kv: -kv[1]["sharpe"]):
        print(f"{n[k]:58s} {m['cagr']*100:6.2f}% {m['vol']*100:5.1f}% {m['sharpe']:6.2f} {m['max_dd']*100:6.1f}% {m['turnover_pa']:7.2f}")
    pt = out["paper_trading_next_week"]
    print(f"\nPaper trading, decision after the {pt['decision_after_close']} close:")
    print("  target weights", pt["target_weights"], "cash", pt["cash"])
    print("  regime", pt["regime_probabilities"], "risk triggers", pt["risk_triggers"] or "none")


if __name__ == "__main__":
    _print(main())
