"""Export the dataset, fitted agent parameters and trained policy weights for the app.

Writes app/bundle.json (embedded into the single-file app by scripts/build_app.py) and
tests/parity_ref.json, the Python reference the JavaScript engine is checked against.

    python scripts/export_app.py --models lstm_s0 lstm_s1 ...
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aqts import config as C
from aqts.pipeline import build_market, run_policy
from aqts.policy import ScoreNet, export_net, make_policy_fn


def load_nets(tags):
    nets, L = [], None
    for tag in tags:
        ck = torch.load(C.MODELS_DIR / f"{tag}.pt", weights_only=False)
        L = ck["hp"]["seq_len"]
        n = ScoreNet(K=8, seq_len=L)
        n.load_state_dict(ck["state_dict"])
        nets.append(n.eval())
    return nets, L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    a = ap.parse_args()
    m = build_market()
    p = m.panel
    nets, L = load_nets(a.models)
    cfg = C.Config()
    r4 = lambda A: [[round(float(v), 4) for v in A[:, i]] for i in range(A.shape[1])]
    bundle = {
        "meta": {"data_end": C.DATA_END, "train_end": C.TRAIN_END, "val_end": C.VAL_END, "warmup": C.WARMUP,
                 "market": C.MARKET, "core": C.CORE,
                 "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ"),
                 "source": "Alpha Vantage weekly adjusted prices and Treasury constant-maturity yields",
                 "models": a.models},
        "dates": [str(d) for d in p.dates],
        "assets": [{"sym": s, "name": C.POOL[s]} for s in p.assets],
        "O": r4(p.O), "H": r4(p.H), "L": r4(p.L), "C": r4(p.Cl),
        "DV": [[int(round(v / 1e3)) for v in p.DV[:, i]] for i in range(p.DV.shape[1])],
        "y3m": [round(float(v), 2) for v in p.y3m], "y10": [round(float(v), 2) for v in p.y10],
        "model": {"features": C.ASSET_FEATURES, "scaler": m.scaler.to_dict(), "pred": m.predictor.to_dict(),
                  "hmm": m.regime.to_dict(), "mkt": m.mkt_scale, "nets": [export_net(n) for n in nets],
                  "seq_len": L, "cfg": cfg.to_dict()},
    }
    ev = C.RESULTS_DIR / "evaluation.json"
    if ev.exists():
        bundle["research"] = json.loads(ev.read_text())
    out = C.ROOT / "app" / "bundle.json"
    out.write_text(json.dumps(bundle, separators=(",", ":")))
    print("bundle", round(out.stat().st_size / 1e6, 2), "MB", "nets", len(nets), "seq_len", L)

    # parity reference: CORE universe, validation -> end of data
    idx = [m.assets.index(s) for s in C.CORE]
    # start 26 weeks into validation so no LSTM history window reaches back into training rows,
    # where Python uses out-of-fold prediction scores and the app uses the final model
    t0, t1 = m.splits["val"][0] + 26, p.T - 1
    res = run_policy(m, idx, make_policy_fn(nets, L), t0, t1, cfg, seq_len=L)
    ts = [t0, t0 + 57, m.splits["test"][0] + 11, p.T - 2]
    ref = {"idx": idx, "t0": t0, "t1": t1, "W": res["W"].round(10).tolist(), "ret": res["ret"].tolist(),
           "cost": res["cost"].tolist(), "sample_t": ts, "X": [m.X[t].round(10).tolist() for t in ts],
           "Gs": [m.Gs[t].round(10).tolist() for t in ts], "S": [m.S[t][:3, :3].tolist() for t in ts],
           "regime_p": [m.regime_p[t].tolist() for t in ts]}
    (C.ROOT / "tests" / "parity_ref.json").write_text(json.dumps(ref))


if __name__ == "__main__":
    main()
