"""Train one PPO smart order router and save it.

    python scripts/train.py --config configs/default.yaml --out results/models/my_agent.pt
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rlsor.agents.ppo import PPOTrainer, RLPolicy, save_policy  # noqa: E402
from rlsor.config import Config  # noqa: E402
from rlsor.env.execution_env import ExecutionEnv  # noqa: E402
from rlsor.evaluation.runner import run_strategy  # noqa: E402
from rlsor.factory import scenarios, train_envs  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", default=None)
ap.add_argument("--iterations", type=int, default=None)
ap.add_argument("--feedforward", action="store_true", help="no GRU (ablation)")
ap.add_argument("--out", default="results/models/ppo_sor.pt")
args = ap.parse_args()

torch.set_num_threads(min(4, os.cpu_count() or 1))
cfg = Config.load(args.config)
if args.iterations:
    cfg.train.iterations = args.iterations
val = scenarios(cfg, cfg.train.val_period, n=300, seed=11)
venv = ExecutionEnv(cfg)
trainer = PPOTrainer(cfg, train_envs(cfg, cfg.train.episodes_per_iter), recurrent=not args.feedforward)
net = trainer.train(lambda tr: float(run_strategy(venv, RLPolicy(tr.net), val)["is_bps"].mean()))
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
save_policy(net, cfg, args.out, {"best_val_is_bps": trainer.best_val})
print(f"Saved {args.out} (best validation IS {trainer.best_val:.2f} bps)")
