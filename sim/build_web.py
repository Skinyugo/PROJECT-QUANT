"""Build the interactive simulator page.

    python -m sim.run && python -m sim.build_web && node sim/web/parity.cjs

Writes
  results/sim/simulator.html   one self-contained file: open it in any browser, works offline
  sim/web/dist/                index.html + engine.js + data.json, the same page as separate files

The data bundle holds the 10 core ETFs' adjusted prices, the risk-free rate, the Prediction Agent's
scores and the Regime Agent's probabilities (both fitted on training/validation weeks only), the
committed weekly results of the shipped PPO-LSTM system, and Python reference returns that
sim/web/parity.cjs checks the JavaScript engine against.
"""
from __future__ import annotations

import json
import math

import numpy as np

from .agents import Coordinator, PredictionAgent, RegimeAgent, RiskLimits
from .benchmarks import LABELS, strategies
from .costs import make_cost
from .data import CORE, ROOT, load_panel
from .engine import run

WEB = ROOT / "sim" / "web"
DIST = WEB / "dist"
OUT = ROOT / "results" / "sim"


def _num(x, nd=None):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return None
    return round(float(x), nd) if nd is not None else float(x)


def bundle() -> dict:
    p = load_panel()
    core = p.idx(CORE)
    sp = p.splits
    cost = make_cost(p)
    sim = json.loads((OUT / "simulation.json").read_text())
    committed = json.loads((ROOT / "results" / "evaluation.json").read_text())
    tilt = float(sim["tilt"]["chosen"])
    regime = RegimeAgent(p, sp["train"])
    pred = PredictionAgent(p, core, sp)
    L = RiskLimits()

    # Python reference returns for the parity check
    parity = {}
    for split in ("val", "test"):
        t0, t1 = sp[split]
        cases = {"agents": dict(tilt=tilt), "agents_eq": dict(tilt=0.0), "agents_norisk": dict(tilt=tilt, use_risk=False)}
        for k, kw in cases.items():
            c = Coordinator(p, core, t0, predictor=pred, regime=regime, **kw)
            parity[f"{k}/{split}"] = run(p, core, c, t0, t1, cost)["ret"].tolist()
        for k, dec in strategies(p, t0).items():
            parity[f"{k}/{split}"] = run(p, core, dec, t0, t1, cost)["ret"].tolist()

    return {
        "meta": {"title": "Quant ETF simulator", "source": "Alpha Vantage weekly adjusted bars and Treasury yields, committed in data/raw",
                 "missing_assets": p.missing, "regimes": RegimeAgent.STATES,
                 "prediction": {k: pred.diagnostics[k] for k in ("alpha", "rank_ic_val", "rank_ic_test")}},
        "dates": [str(d.date()) for d in p.dates],
        "assets": CORE,
        "splits": {k: [a, b] for k, (a, b) in sp.items()},
        "defaults": {"tilt": tilt, "max_weight": L.max_weight, "dd_brake": L.dd_brake, "dd_release": L.dd_release,
                     "brake_exposure": L.brake_exposure, "vol_cap": L.vol_cap, "cov_window": L.cov_window,
                     "cvar_cap": L.cvar_cap, "cvar_window": L.cvar_window, "band": L.band},
        "benchmarks": LABELS,
        "O": [[_num(v) for v in row] for row in p.O[:, core]],
        "C": [[_num(v) for v in row] for row in p.C[:, core]],
        "DV": [[int(round(v)) for v in row] for row in p.DV[:, core]],
        "rf": [_num(v) for v in p.rf],
        "score": [[_num(v, 12) for v in pred.score(t)] for t in range(p.T)],
        "regime": [[_num(v, 4) for v in row] for row in regime.prob],
        "rl": {"t0": sp["test"][0], "cum": committed["series_test"]["system"],
               "label": "Shipped PPO-LSTM (original results)"},
        "parity": parity,
    }


def main() -> None:
    b = bundle()
    data = json.dumps(b, separators=(",", ":"))
    engine = (WEB / "engine.js").read_text()
    page = (WEB / "app.html").read_text()
    DIST.mkdir(parents=True, exist_ok=True)
    (DIST / "data.json").write_text(data)
    (DIST / "engine.js").write_text(engine)
    (DIST / "index.html").write_text(page.replace("<!--ENGINE-->", '<script src="engine.js"></script>')
                                     .replace("<!--DATA-->", ""))
    inline = (page.replace("<!--ENGINE-->", "<script>\n" + engine.replace("</", "<\\/") + "\n</script>")
              .replace("<!--DATA-->", '<script id="bundle" type="application/json">' + data.replace("</", "<\\/") + "</script>"))
    (OUT / "simulator.html").write_text(inline)
    print(f"results/sim/simulator.html {len(inline) / 1e6:.2f} MB; sim/web/dist/ data.json {len(data) / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
