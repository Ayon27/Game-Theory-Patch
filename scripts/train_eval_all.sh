#!/usr/bin/env bash
# ==============================================================================
# Full sequential pipeline on ONE GPU, in a single SLURM job:
#   1. train all VisA classes (multi-task TRADES, fg-aware anomalies, EMA)
#   2. clean evaluation of the EMA checkpoints (all classes)
#   3. adversarial evaluation, PatchGuard protocol PGD-1000 (image AUROC = detection
#      attack, pixel AUROC = flip attack), all classes
#
# Submit it (branch guard + resources) with:
#   scripts/submit.sh train_eval_all 96 ./scripts/train_eval_all.sh
#
# Env: RUN_NAME (default dino_trades), DATASET (visa), WHICH (ema|last),
#      CLASSES (override class list), EPOCHS (300), EXTRA_ARGS (extra train flags),
#      SKIP_EXISTING=1 (skip classes whose run already has a DONE marker).
# ==============================================================================
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if [ "${CONDA_DEFAULT_ENV:-}" != "torch311" ]; then
    command -v module &> /dev/null && module load conda/latest 2>/dev/null || true
    source /work/pi_kaleel_mahmood_uri_edu/syed_uri/.conda/envs/torch311/bin/activate 2>/dev/null \
        || { eval "$(conda shell.bash hook 2>/dev/null)"; conda activate torch311; }
fi

DATASET="${DATASET:-visa}"
RUN_NAME="${RUN_NAME:-dino_trades}"
WHICH="${WHICH:-ema}"
EPOCHS="${EPOCHS:-300}"
CLASSES="${CLASSES:-candle capsules cashew chewinggum fryum macaroni1 macaroni2 pcb1 pcb2 pcb3 pcb4 pipe_fryum}"
[ "${SKIP_EXISTING:-0}" = "1" ] && export EXTRA_ARGS="${EXTRA_ARGS:-} --skip_existing"

echo "################################################################################"
echo "# PIPELINE  run_name=${RUN_NAME}  dataset=${DATASET}  which=${WHICH}  epochs=${EPOCHS}"
echo "# classes: ${CLASSES}"
echo "################################################################################"

echo ""; echo ">>> [1/3] TRAINING ALL CLASSES (sequential)"
for CLS in ${CLASSES}; do
    echo "---- train ${CLS} ----"
    RUN_NAME="${RUN_NAME}" DATASET="${DATASET}" ./scripts/train_dino_class.sh "${CLS}" "${EPOCHS}"
done

echo ""; echo ">>> [2/3] CLEAN EVALUATION (${WHICH} checkpoints, all classes)"
python3 -u run_eval_clean.py --model_name dino --dataset "${DATASET}" --class_name all \
    --run_name "${RUN_NAME}" --which "${WHICH}" --top_k_patch 5 \
    --log_file "logs/eval_clean_${RUN_NAME}_${DATASET}.log"

echo ""; echo ">>> [3/3] ADVERSARIAL EVALUATION (PGD-1000, PatchGuard protocol, all classes)"
python3 -u run_eval_adv.py --run_name "${RUN_NAME}" --which "${WHICH}" --model_name dino \
    --dataset "${DATASET}" --class_name all --protocol pg --steps 1000 \
    --attacks pgd --top_k_patch 5 --tag "${RUN_NAME}_pg1000"
python3 tools/summarize_results.py "${RUN_NAME}_pg1000"

echo ""; echo "################################################################################"
echo "# PIPELINE COMPLETE. Checkpoints: checkpoints/runs/${RUN_NAME}/  Results: results/${RUN_NAME}_pg1000/"
echo "################################################################################"
