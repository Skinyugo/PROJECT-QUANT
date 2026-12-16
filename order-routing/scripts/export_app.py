"""Build the offline interactive app: one self-contained HTML file.

Inlines app/engine.js (the JavaScript port of the simulator, environment,
benchmarks and network) and the trained PPO weights (base64 float32) into
app/template.html, and writes app/order_routing_sim.html. The page makes no
network requests: open it straight from disk.

    python scripts/export_app.py                     # uses results/models/ppo_sor.pt
    python scripts/export_app.py --check             # also run the Python-vs-JS parity test
"""
from __future__ import annotations

import argparse
import base64
import dataclasses
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from rlsor.agents.baselines import MLSignalRouter, default_baselines  # noqa: E402
from rlsor.agents.ppo import RLPolicy, load_policy  # noqa: E402
from rlsor.config import Config  # noqa: E402
from rlsor.env.execution_env import OBS_DIM, ExecutionEnv  # noqa: E402
from rlsor.factory import scenarios  # noqa: E402


def export_weights(net) -> dict:
    sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in net.state_dict().items()
          if not k.startswith("value")}
    tensors, chunks, offset = {}, [], 0
    for k, a in sd.items():
        tensors[k] = {"shape": list(a.shape), "offset": offset, "size": int(a.size)}
        chunks.append(a.ravel())
        offset += a.size
    flat = np.concatenate(chunks).astype("<f4")
    return {"tensors": tensors, "hidden": net.hidden, "recurrent": bool(net.recurrent),
            "action_dims": list(net.action_dims),
            "weights_b64": base64.b64encode(flat.tobytes()).decode("ascii")}


def fit_ml(cfg):
    env = ExecutionEnv(cfg)
    ml = MLSignalRouter.fit(env, scenarios(cfg, cfg.train.train_period, n=400, seed=5))
    return ml


def parity_fixture(cfg, net, ml, n=12):
    """Python runs on test scenarios, with the random arrays the JS must reuse."""
    env = ExecutionEnv(cfg)
    strategies = default_baselines() + [ml, RLPolicy(net)]
    out = []
    for sc in scenarios(cfg, cfg.train.test_period, n=n, seed=123):
        rec = {"scenario": {"regime": dataclasses.asdict(sc.regime), "side": sc.side, "pct_adv": sc.pct_adv,
                            "horizon": sc.horizon, "start_frac": sc.start_frac},
               "is_bps": {}}
        for s in strategies:
            obs = env.reset(sc)
            s.reset(env)
            if "exo" not in rec:
                rec["exo"] = env.sim.exo.tolist()
                rec["uni"] = env.sim.uni.tolist()
                rec["obs0"] = obs.tolist()
            done = False
            while not done:
                obs, _, done, info = env.step_order(*s.act(env, obs))
            rec["is_bps"][s.name] = info["summary"]["is_bps"]
        out.append(rec)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(ROOT, "results", "models", "ppo_sor.pt"))
    ap.add_argument("--summary", default=os.path.join(ROOT, "results", "summary.json"))
    ap.add_argument("--out", default=os.path.join(ROOT, "app", "order_routing_sim.html"))
    ap.add_argument("--check", action="store_true", help="run the Python-vs-JS parity test")
    args = ap.parse_args()

    cfg = Config()
    net = load_policy(args.model, OBS_DIM)
    model = export_weights(net)
    ml = fit_ml(cfg)
    model["ml_weights"] = [float(x) for x in ml.w]
    model["ml_accuracy"] = float(getattr(ml, "train_accuracy", float("nan")))
    study = None
    if os.path.exists(args.summary):
        with open(args.summary) as f:
            study = json.load(f)

    app_dir = os.path.join(ROOT, "app")
    with open(os.path.join(app_dir, "engine.js")) as f:
        engine = f.read()
    with open(os.path.join(app_dir, "template.html")) as f:
        html = f.read()
    payload = json.dumps({"model": model, "study": study}, separators=(",", ":"))
    html = (html.replace("/*__ENGINE__*/", engine)
                .replace("/*__DATA__*/null", payload))
    with open(args.out, "w") as f:
        f.write(html)
    print(f"wrote {args.out} ({os.path.getsize(args.out) / 1e6:.2f} MB)")

    if args.check:
        fixture = parity_fixture(cfg, net, ml)
        with tempfile.TemporaryDirectory() as tmp:
            fx = os.path.join(tmp, "fixture.json")
            md = os.path.join(tmp, "model.json")
            with open(fx, "w") as f:
                json.dump(fixture, f)
            with open(md, "w") as f:
                json.dump(model, f)
            r = subprocess.run(["node", os.path.join(app_dir, "parity_check.js"), fx, md],
                               capture_output=True, text=True)
            print(r.stdout, r.stderr)
            if r.returncode != 0:
                sys.exit(r.returncode)


if __name__ == "__main__":
    main()
