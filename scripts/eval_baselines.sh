#!/usr/bin/env bash
# Baseline table: pre-fix checkpoints (v0_noreg) and PatchGuard released weights.
#   v0_noreg (pre-fix checkpoints = alpha=0 ablation) and PatchGuard's released weights,
#   under identical attacks: strong PGD-100 (2 restarts) and PatchGuard-protocol PGD-1000.
# Usage: scripts/eval_baselines.sh            (DRY_RUN=1 to preview)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
S=scripts/submit.sh
CLASSES="candle capsules cashew chewinggum fryum macaroni1 macaroni2 pcb1 pcb2 pcb3 pcb4 pipe_fryum"

for SRC in "--run_name v0_noreg --model_name dino" "--baseline patchguard"; do
  TAG=$(echo "$SRC" | awk '{print $2}')
  for CLS in $CLASSES; do
    $S "p1_${TAG}_${CLS}_s100" 12 python3 -u run_eval_adv.py $SRC --classes "$CLS" \
        --protocol strong --steps 100 --restarts 2 --attacks pgd apgd --monotonic_check \
        --tag "p1_${TAG}_strong100"
    $S "p1_${TAG}_${CLS}_pg1000" 12 python3 -u run_eval_adv.py $SRC --classes "$CLS" \
        --protocol pg --steps 1000 --tag "p1_${TAG}_pg1000"
  done
done
# Black-box gradient-masking check on 4 classes
for SRC in "--run_name v0_noreg --model_name dino" "--baseline patchguard"; do
  TAG=$(echo "$SRC" | awk '{print $2}')
  $S "p1_${TAG}_square" 24 python3 -u run_eval_adv.py $SRC --classes capsules fryum candle macaroni2 \
      --attacks square --square_queries 5000 --tag "p1_${TAG}_square5000"
done
