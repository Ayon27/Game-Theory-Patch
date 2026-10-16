#!/usr/bin/env bash
# ==============================================================================
# Train one class: DINOv2 ViT-S + multi-task TRADES (threat-aligned inner max,
# attention regularizer, EMA, foreground-aware pseudo-anomalies).
# Output: checkpoints/runs/<RUN_NAME>/<DATASET>_<CLASS>/{last.pth, ema.pth, config.json, metrics.jsonl, DONE}
#
# Usage: ./scripts/train_dino_class.sh <CLASS> [EPOCHS] [BATCH_SIZE] [LR] [BETA]
#   env: RUN_NAME (default dino_trades), DATASET (visa), EXTRA_ARGS (extra CLI flags)
# ==============================================================================
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if [ "${CONDA_DEFAULT_ENV:-}" != "torch311" ]; then
    command -v module &> /dev/null && module load conda/latest 2>/dev/null || true
    source /work/pi_kaleel_mahmood_uri_edu/syed_uri/.conda/envs/torch311/bin/activate 2>/dev/null \
        || { eval "$(conda shell.bash hook 2>/dev/null)"; conda activate torch311; }
fi

CLASS_NAME="${1:?usage: $0 <CLASS> [EPOCHS] [BATCH_SIZE] [LR] [BETA]}"
EPOCHS="${2:-300}"
BATCH_SIZE="${3:-32}"
LR="${4:-0.00004}"
BETA="${5:-2.0}"
DATASET="${DATASET:-visa}"
TRAINING_MODE="${TRAINING_MODE:-trades}"
RUN_NAME="${RUN_NAME:-dino_${TRAINING_MODE}}"
STEP_TRAIN="${STEP_TRAIN:-50}"
LOGDIR="logs/${RUN_NAME}"
mkdir -p "${LOGDIR}"
LOG="${LOGDIR}/train_${DATASET}_${CLASS_NAME}_$(date +%Y%m%d_%H%M%S).log"

echo ">>> Training ${CLASS_NAME} (mode=${TRAINING_MODE}, epochs=${EPOCHS}, steps=${STEP_TRAIN}) -> checkpoints/runs/${RUN_NAME}/${DATASET}_${CLASS_NAME} (log: ${LOG})"

if [ "${TRAINING_MODE}" = "ramp" ]; then
    python3 -u run_adv_training.py \
        --model_name dino --dataset "${DATASET}" --class_name "${CLASS_NAME}" \
        --epochs "${EPOCHS}" --train_batch_size "${BATCH_SIZE}" --lr "${LR}" \
        --optimizer adamw --training_mode ramp \
        --step_train "${STEP_TRAIN}" \
        --ramp_beta "${RAMP_BETA:-6.0}" --ramp_lbd "${RAMP_LBD:-1.5}" \
        --ramp_source_norm "${RAMP_SOURCE_NORM:-linf}" --ramp_target_norm "${RAMP_TARGET_NORM:-l1}" \
        --ramp_inner_obj "${RAMP_INNER_OBJ:-ce}" --ramp_attack "${RAMP_ATTACK:-pgd}" \
        --use_attention_reg --reg_type kl_uniform --reg_alpha 1.0 \
        --ema --anomaly_gen fgaware --top_k_patch 5 \
        --run_name "${RUN_NAME}" ${EXTRA_ARGS:-} 2>&1 | tee -a "${LOG}"
elif [ "${TRAINING_MODE}" = "patchguard" ]; then
    python3 -u run_adv_training.py \
        --model_name dino --dataset "${DATASET}" --class_name "${CLASS_NAME}" \
        --epochs "${EPOCHS}" --train_batch_size "${BATCH_SIZE}" --lr "${LR}" \
        --optimizer adamw --training_mode patchguard \
        --step_train "${STEP_TRAIN}" \
        --use_attention_reg --reg_type kl_uniform --reg_alpha 1.0 \
        --ema --anomaly_gen fgaware --top_k_patch 5 \
        --run_name "${RUN_NAME}" ${EXTRA_ARGS:-} 2>&1 | tee -a "${LOG}"
else
    python3 -u run_adv_training.py \
        --model_name dino --dataset "${DATASET}" --class_name "${CLASS_NAME}" \
        --epochs "${EPOCHS}" --train_batch_size "${BATCH_SIZE}" --lr "${LR}" --beta "${BETA}" \
        --optimizer adamw --training_mode trades \
        --step_train "${STEP_TRAIN}" \
        --inner_obj "${INNER_OBJ:-kl+threat}" --lambda_img "${LAMBDA_IMG:-0.25}" --lambda_patch "${LAMBDA_PATCH:-1.0}" --lambda_score "${LAMBDA_SCORE:-1.0}" \
        --use_attention_reg --reg_type kl_uniform --reg_alpha 1.0 \
        --ema --anomaly_gen fgaware --top_k_patch 5 \
        --run_name "${RUN_NAME}" ${EXTRA_ARGS:-} 2>&1 | tee -a "${LOG}"
fi
