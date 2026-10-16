#!/usr/bin/env bash
# ==============================================================================
# One-class pipeline (single SLURM job): train -> clean eval -> adv eval (PGD-1000).
#   image AUROC = detection attack, pixel AUROC = flip attack (PatchGuard protocol).
#
# Usage:   ./scripts/train_eval_class.sh <CLASS> [EPOCHS]
# Env:     RUN_NAME (dino_trades), DATASET (visa), WHICH (ema|last), EXTRA_ARGS, SKIP_EXISTING=1
# Output:  checkpoints/runs/<RUN_NAME>/<DATASET>_<CLASS>/   results/<RUN_NAME>_pg1000/<CLASS>.json
# ==============================================================================
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if [ "${CONDA_DEFAULT_ENV:-}" != "torch311" ]; then
    command -v module &> /dev/null && module load conda/latest 2>/dev/null || true
    source /work/pi_kaleel_mahmood_uri_edu/syed_uri/.conda/envs/torch311/bin/activate 2>/dev/null \
        || { eval "$(conda shell.bash hook 2>/dev/null)"; conda activate torch311; }
fi

CLS="${1:?usage: $0 <CLASS> [EPOCHS]}"
EPOCHS="${2:-300}"
DATASET="${DATASET:-visa}"
TRAINING_MODE="${TRAINING_MODE:-trades}"
RUN_NAME="${RUN_NAME:-dino_${TRAINING_MODE}}"
WHICH="${WHICH:-ema}"
[ "${SKIP_EXISTING:-0}" = "1" ] && export EXTRA_ARGS="${EXTRA_ARGS:-} --skip_existing"

# All logs for this run live under logs/<RUN_NAME>/ so post-loss-fix runs are unmistakable.
LOGDIR="logs/${RUN_NAME}"
mkdir -p "${LOGDIR}"

echo "#### [${CLS}] train -> clean eval -> adv PGD-1000  (run_name=${RUN_NAME}, mode=${TRAINING_MODE}, which=${WHICH}) ####"

echo ">>> [1/3] train ${CLS}"
RUN_NAME="${RUN_NAME}" DATASET="${DATASET}" TRAINING_MODE="${TRAINING_MODE}" STEP_TRAIN="${STEP_TRAIN:-50}" RAMP_INNER_OBJ="${RAMP_INNER_OBJ:-}" ./scripts/train_dino_class.sh "${CLS}" "${EPOCHS}"

echo ">>> [2/3] clean eval ${CLS}"
python3 -u run_eval_clean.py --model_name dino --dataset "${DATASET}" --classes "${CLS}" \
    --run_name "${RUN_NAME}" --which "${WHICH}" --top_k_patch 5 \
    --log_file "${LOGDIR}/eval_clean_${DATASET}_${CLS}.log"

echo ">>> [3/3] adv eval ${CLS} (PGD-1000, PatchGuard protocol)"
python3 -u run_eval_adv.py --run_name "${RUN_NAME}" --which "${WHICH}" --model_name dino \
    --dataset "${DATASET}" --classes "${CLS}" --protocol pg --steps 1000 \
    --attacks pgd --top_k_patch 5 --tag "${RUN_NAME}_pg1000"

echo "#### [${CLS}] done. results/${RUN_NAME}_pg1000/${CLS}.json ####"
