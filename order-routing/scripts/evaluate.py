"""Evaluate a saved agent against the benchmarks on any period or regime.

    python scripts/evaluate.py --model results/models/ppo_sor.pt
    python scripts/evaluate.py --model results/models/ppo_sor.pt --regime stressed --n 300
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rlsor.agents.baselines import default_baselines  # noqa: E402
from rlsor.agents.ppo import RLPolicy, load_policy  # noqa: E402
from rlsor.config import Config  # noqa: E402
from rlsor.env.execution_env import OBS_DIM, ExecutionEnv  # noqa: E402
from rlsor.evaluation import metrics, stats  # noqa: E402
from rlsor.evaluation.runner import run_all  # noqa: E402
from rlsor.factory import scenarios  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--config", default=None)
ap.add_argument("--start", default=None)
ap.add_argument("--end", default=None)
ap.add_argument("--regime", default=None, help="force every day into one regime")
ap.add_argument("--n", type=int, default=None, help="random orders (default: 2 per day)")
args = ap.parse_args()

cfg = Config.load(args.config)
period = (args.start or cfg.train.test_period[0], args.end or cfg.train.test_period[1])
scs = scenarios(cfg, period, n=args.n, per_day=2, seed=23, regime_override=args.regime)
env = ExecutionEnv(cfg)
agent = RLPolicy(load_policy(args.model, OBS_DIM))
res = run_all(env, default_baselines() + [agent], scs)
print(metrics.summary_table(res).round(2).to_string())
print()
print(stats.paired_comparison(res, agent.name)[["baseline", "saving_bps", "ci_lo", "ci_hi",
                                                "p_holm", "win_rate"]].round(3).to_string(index=False))
