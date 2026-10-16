#!/usr/bin/env bash
# ==============================================================================
# Submit ONE SLURM job per class: each runs train -> clean eval -> adv PGD-1000.
# Jobs run in parallel as GPUs free up, so wall-clock ~= one class.
#
#   scripts/launch_all_classes.sh                 # all 12 VisA classes
#   scripts/launch_all_classes.sh candle fryum    # a subset
#   DRY_RUN=1 scripts/launch_all_classes.sh       # preview without submitting
#
# Env: HOURS (24), EPOCHS (300), RUN_NAME (dino_trades), SKIP_EXISTING=1,
#      EXTRA_ARGS (extra train flags, e.g. "--beta 4.0")
# After they finish:  python tools/summarize_results.py ${RUN_NAME:-dino_trades}_pg1000
# ==============================================================================
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
HOURS="${HOURS:-24}"
EPOCHS="${EPOCHS:-300}"
RUN_NAME="${RUN_NAME:-dino_trades}"
CLASSES=("$@")
[ ${#CLASSES[@]} -eq 0 ] && CLASSES=(candle capsules cashew chewinggum fryum macaroni1 macaroni2 pcb1 pcb2 pcb3 pcb4 pipe_fryum)

for CLS in "${CLASSES[@]}"; do
    RUN_NAME="${RUN_NAME}" SKIP_EXISTING="${SKIP_EXISTING:-0}" EXTRA_ARGS="${EXTRA_ARGS:-}" \
        scripts/submit.sh "te_${RUN_NAME}_${CLS}" "${HOURS}" \
        ./scripts/train_eval_class.sh "${CLS}" "${EPOCHS}"
done
echo "Submitted ${#CLASSES[@]} job(s). Watch: squeue -u \$USER | grep te_${RUN_NAME}"
