"""Step 4 - train one PPO policy (feed-forward or LSTM) with validation checkpointing.

    python scripts/train.py --arch lstm --seed 0 --steps 150000 --tag lstm_s0

Chronological protocol: episodes are sampled only from the training weeks; every
`--eval-every` steps the deterministic policy is scored on the validation weeks and the
best checkpoint (highest mean validation reward) is kept. Test data is never touched here.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv

from aqts import config as C
from aqts.env import TradingEnv
from aqts.metrics import summary
from aqts.pipeline import build_market, run_policy
from aqts.policy import AgentPolicy, ScoreNet, make_policy_fn


def make_cfg(a) -> C.Config:
    cfg = C.Config()
    cfg.reward.beta, cfg.reward.lam = a.beta, a.lam
    cfg.use_regime, cfg.use_prediction, cfg.use_risk_agent = not a.no_regime, not a.no_pred, not a.no_risk
    return cfg


def evaluate(m, net, seq_len, cfg, split, universe=C.CORE) -> dict:
    idx = [m.assets.index(s) for s in universe]
    t0, t1 = m.splits[split]
    res = run_policy(m, idx, make_policy_fn(net, seq_len), t0, t1, cfg, seq_len=seq_len)
    out = summary(res["ret"], res["rf"], res["turnover"], res["cost"])
    rw = cfg.reward
    # the training objective, recomputed from realised quantities
    out["utility"] = float(np.mean(res["gross"] - rw.lam * res["cost"]) * 100)
    return out, res


class ValCheckpoint(BaseCallback):
    def __init__(self, m, seq_len, cfg, every):
        super().__init__()
        self.m, self.seq_len, self.cfg, self.every = m, seq_len, cfg, every
        self.curve, self.best, self.best_sd, self.next = [], -np.inf, None, every

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.next:
            self.next += self.every
            net = self.model.policy.mlp_extractor
            net.eval()
            val, res = evaluate(self.m, net, self.seq_len, self.cfg, "val")
            rw = self.cfg.reward
            score = val["sharpe"]
            self.curve.append({"steps": self.num_timesteps, "val_sharpe": val["sharpe"], "val_cagr": val["cagr"],
                               "val_max_dd": val["max_dd"], "val_turnover": val["turnover_pa"]})
            if score > self.best:
                self.best = score
                self.best_sd = {k: v.clone() for k, v in net.state_dict().items()}
                self.best_step = self.num_timesteps
            net.train()
        return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="mlp", choices=["mlp", "lstm"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=150_000)
    ap.add_argument("--eval-every", type=int, default=10_240)
    ap.add_argument("--beta", type=float, default=C.RewardParams().beta)
    ap.add_argument("--lam", type=float, default=C.RewardParams().lam)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--gamma", type=float, default=0.9)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--seq-len", type=int, default=C.SEQ_LEN)
    ap.add_argument("--no-regime", action="store_true")
    ap.add_argument("--no-pred", action="store_true")
    ap.add_argument("--no-risk", action="store_true")
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()
    tag = a.tag or f"{a.arch}_s{a.seed}"
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    cfg = make_cfg(a)
    L = a.seq_len if a.arch == "lstm" else 0
    m = build_market()
    K = 8
    venv = DummyVecEnv([lambda: TradingEnv(m, "train", K=K, seq_len=L, cfg=cfg) for _ in range(8)])
    venv.seed(a.seed)
    model = PPO(AgentPolicy, venv, policy_kwargs=dict(net_kwargs=dict(K=K, seq_len=L), log_std_init=-1.0),
                n_steps=256, batch_size=256, n_epochs=a.epochs, learning_rate=lambda f: a.lr * (0.1 + 0.9 * f),
                gamma=a.gamma, gae_lambda=0.9,
                clip_range=0.2, ent_coef=0.0, max_grad_norm=0.5, seed=a.seed, device="cpu", verbose=0)
    cb = ValCheckpoint(m, L, cfg, a.eval_every)
    t = time.time()
    model.learn(a.steps, callback=cb)
    net = ScoreNet(K=K, seq_len=L)
    net.load_state_dict(cb.best_sd)
    net.eval()
    hp = {"arch": a.arch, "seed": a.seed, "steps": a.steps, "lr": a.lr, "seq_len": L, "beta": a.beta,
          "lam": a.lam, "use_regime": cfg.use_regime, "use_prediction": cfg.use_prediction,
          "use_risk_agent": cfg.use_risk_agent, "n_envs": 8, "n_steps": 256, "batch_size": 256,
          "n_epochs": a.epochs, "gamma": a.gamma, "gae_lambda": 0.9, "lr_schedule": "linear decay to 10%", "clip_range": 0.2, "hidden": 32,
          "lstm_hidden": 16, "K_train": K, "episode_weeks": 104, "selection": "best validation Sharpe"}
    torch.save({"state_dict": cb.best_sd, "hp": hp}, C.MODELS_DIR / f"{tag}.pt")
    out = {"tag": tag, "hp": hp, "train_seconds": round(time.time() - t, 1), "best_step": cb.best_step,
           "curve": cb.curve, "val": evaluate(m, net, L, cfg, "val")[0]}
    (C.RESULTS_DIR / "runs" / f"{tag}.json").write_text(json.dumps(out, indent=1) + "\n")
    print(tag, "best_step", cb.best_step, "val sharpe", round(out["val"]["sharpe"], 3),
          "cagr", round(out["val"]["cagr"], 4), "secs", out["train_seconds"])


if __name__ == "__main__":
    main()
