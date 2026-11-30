#!/usr/bin/env bash
# Full experiment grid (Steps 4 and 6). Two workers; ~30 minutes on 2 CPU cores.
#   Phase 1: PPO vs PPO-LSTM, 5 seeds each
#   Phase 2: architecture chosen by mean validation Sharpe; ablations (3 seeds) and
#            sensitivity runs (2 seeds) on that architecture; LSTM window lengths
set -euo pipefail
cd "$(dirname "$0")/.."
STEPS=${STEPS:-150000}
run() { xargs -P 2 -I{} sh -c "python3 scripts/train.py --steps $STEPS {} 2>&1 | grep -v -i warn"; }

{ for s in 0 1 2 3 4; do echo "--arch mlp --seed $s --tag mlp_s$s"; echo "--arch lstm --seed $s --tag lstm_s$s"; done; } | run

ARCH=$(python3 - <<'PY'
import json, glob, numpy as np
m = {a: np.mean([json.load(open(f))["val"]["sharpe"] for f in glob.glob(f"results/runs/{a}_s[0-9].json")]) for a in ("mlp", "lstm")}
json.dump({"mean_val_sharpe": m, "chosen": max(m, key=m.get)}, open("results/arch_choice.json", "w"), indent=1)
print(max(m, key=m.get))
PY
)
echo "chosen architecture: $ARCH"
{
  for s in 0 1 2; do
    echo "--arch $ARCH --seed $s --no-regime --tag abl_noregime_s$s"
    echo "--arch $ARCH --seed $s --no-pred --tag abl_nopred_s$s"
    echo "--arch $ARCH --seed $s --no-risk --tag abl_norisk_s$s"
  done
  for s in 0 1; do
    echo "--arch $ARCH --seed $s --beta 0 --tag sens_beta0_s$s"
    echo "--arch $ARCH --seed $s --beta 10 --tag sens_beta10_s$s"
    echo "--arch $ARCH --seed $s --lam 3 --tag sens_lam3_s$s"
    echo "--arch $ARCH --seed $s --lr 3e-4 --tag sens_lr3e-4_s$s"
    echo "--arch $ARCH --seed $s --lr 3e-3 --tag sens_lr3e-3_s$s"
    echo "--arch lstm --seed $s --seq-len 6 --tag sens_seq6_s$s"
    echo "--arch lstm --seed $s --seq-len 26 --tag sens_seq26_s$s"
  done
} | run
echo ALL_DONE
