#!/usr/bin/env bash
# ==============================================================================
# Train one class: DINOv2 ViT-S + (TRADES | RAMP | PatchGuard)
# Usage: ./scripts/train_dino_class.sh <CLASS> [EPOCHS] [BATCH_SIZE] [LR] [BETA]
#
# Env (all optional):
#   TRAINING_MODE trades|ramp|patchguard   RUN_NAME   DATASET   STEP_TRAIN (50)   SEED (42)
#   REG_TYPE (kl_uniform) REG_ALPHA (1.0)  -> attention-regularizer ablations (REG_ALPHA=0 disables)
#   DINO_FREEZE none|embed|backbone (embed) PRETRAINED 1|0 (1; 0 = from scratch, as PatchGuard)
#   INNER_TRAIN_MODE 0|1 (0: inner maximization in eval mode, as in TRADES)
#   RANK_WEIGHT (0) RANK_MARGIN (1.0) ADV_BCE_WEIGHT (0) -> detection terms on the attacked images
#   INNER_OBJ (kl+threat) LAMBDA_IMG LAMBDA_PATCH LAMBDA_SCORE -> TRADES only
#   RAMP_*: RAMP_BETA (6.0) RAMP_LBD RAMP_SOURCE_NORM RAMP_TARGET_NORM RAMP_INNER_OBJ RAMP_ATTACK
#   EXTRA_ARGS (appended verbatim)
# ==============================================================================
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
module load conda/latest 2>/dev/null || true
conda activate torch311 2>/dev/null || true

CLASS_NAME="${1:?usage: $0 <CLASS> [EPOCHS] [BATCH_SIZE] [LR] [BETA]}"
EPOCHS="${2:-300}"
BATCH_SIZE="${3:-16}"
LR="${4:-0.00004}"
BETA="${5:-2.0}"
DATASET="${DATASET:-visa}"
TRAINING_MODE="${TRAINING_MODE:-trades}"
RUN_NAME="${RUN_NAME:-dino_${TRAINING_MODE}}"
STEP_TRAIN="${STEP_TRAIN:-50}"
SEED="${SEED:-42}"
LOGDIR="logs/${RUN_NAME}"
mkdir -p "${LOGDIR}"
LOG="${LOGDIR}/train_${DATASET}_${CLASS_NAME}_$(date +%Y%m%d_%H%M%S).log"

echo ">>> Training ${CLASS_NAME} (mode=${TRAINING_MODE}, epochs=${EPOCHS}, steps=${STEP_TRAIN}, bs=${BATCH_SIZE}, seed=${SEED}) -> checkpoints/runs/${RUN_NAME}/${DATASET}_${CLASS_NAME} (log: ${LOG})"

CMD_ARGS=(
    --model_name dino
    --dataset "${DATASET}"
    --class_name "${CLASS_NAME}"
    --epochs "${EPOCHS}"
    --train_batch_size "${BATCH_SIZE}"
    --lr "${LR}"
    --optimizer adamw
    --training_mode "${TRAINING_MODE}"
    --step_train "${STEP_TRAIN}"
    --seed "${SEED}"
    --use_attention_reg
    --reg_type "${REG_TYPE:-kl_uniform}"
    --reg_alpha "${REG_ALPHA:-1.0}"
    --dino_freeze "${DINO_FREEZE:-embed}"
    --rank_weight "${RANK_WEIGHT:-0}"
    --rank_margin "${RANK_MARGIN:-1.0}"
    --adv_bce_weight "${ADV_BCE_WEIGHT:-0}"
    --ema
    --anomaly_gen fgaware
    --top_k_patch 5
    --run_name "${RUN_NAME}"
)
[ "${PRETRAINED:-1}" = "0" ] && CMD_ARGS+=(--no-pretrained)
[ "${INNER_TRAIN_MODE:-0}" = "1" ] && CMD_ARGS+=(--inner_train_mode)

if [ "${TRAINING_MODE}" = "ramp" ]; then
    CMD_ARGS+=(
        --ramp_beta "${RAMP_BETA:-6.0}"
        --ramp_lbd "${RAMP_LBD:-1.5}"
        --ramp_source_norm "${RAMP_SOURCE_NORM:-linf}"
        --ramp_target_norm "${RAMP_TARGET_NORM:-l1}"
        --ramp_inner_obj "${RAMP_INNER_OBJ:-ce}"
        --ramp_attack "${RAMP_ATTACK:-pgd}"
    )
elif [ "${TRAINING_MODE}" = "trades" ]; then
    CMD_ARGS+=(
        --beta "${BETA}"
        --inner_obj "${INNER_OBJ:-kl+threat}"
        --lambda_img "${LAMBDA_IMG:-0.25}"
        --lambda_patch "${LAMBDA_PATCH:-1.0}"
        --lambda_score "${LAMBDA_SCORE:-1.0}"
    )
fi

python3 -u run_adv_training.py "${CMD_ARGS[@]}" ${EXTRA_ARGS:-} 2>&1 | tee -a "${LOG}"
