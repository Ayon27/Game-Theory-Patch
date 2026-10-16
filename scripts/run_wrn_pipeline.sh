#!/usr/bin/env bash
# ==============================================================================
# WRN Complete Pipeline: Train -> Clean Eval -> Adversarial Eval (PGD-1000)
# ==============================================================================
# Usage:
#   ./scripts/run_wrn_pipeline.sh [CLASS_NAME] [EPOCHS] [STEPS]
#
# Examples:
#   ./scripts/run_wrn_pipeline.sh candle 100 1000   # Train & Eval single class
#   ./scripts/run_wrn_pipeline.sh all 100 1000      # Train & Eval all 12 VisA classes
#   ./scripts/run_wrn_pipeline.sh all               # Defaults to all classes, 100 epochs, 1000 steps
# ==============================================================================

set -eo pipefail

# Ensure conda environment is activated
if [ -z "${CONDA_DEFAULT_ENV:-}" ] || [ "${CONDA_DEFAULT_ENV}" != "torch311" ]; then
    echo "[SETUP] Activating torch311 conda environment..."
    # Attempt to load conda module on HPC cluster if available
    if command -v module &> /dev/null; then
        module load conda/latest 2>/dev/null || true
    fi
    # Source conda init
    if [ -f "/work/pi_kaleel_mahmood_uri_edu/syed_uri/.conda/envs/torch311/bin/activate" ]; then
        source "/work/pi_kaleel_mahmood_uri_edu/syed_uri/.conda/envs/torch311/bin/activate"
    elif [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
        source "$HOME/miniconda3/etc/profile.d/conda.sh"
        conda activate torch311
    else
        eval "$(conda shell.bash hook 2>/dev/null)" || true
        conda activate torch311 || true
    fi
fi

# Pipeline Configuration
CLASS_NAME="${1:-all}"
EPOCHS="${2:-100}"
STEPS="${3:-1000}"
DATASET="${DATASET:-visa}"
BATCH_SIZE="${BATCH_SIZE:-16}"
LR="${LR:-0.03}"
EPSILON="${EPSILON:-0.031372549}"  # 8.0 / 255.0
TOP_K="${TOP_K:-5}"
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")

mkdir -p logs checkpoints/wrn

TRAIN_LOG="logs/train_wrn_${DATASET}_${CLASS_NAME}_${TIMESTAMP}.log"
CLEAN_LOG="logs/eval_clean_wrn_${DATASET}_${CLASS_NAME}_${TIMESTAMP}.log"
ADV_LOG="logs/eval_adv_wrn_pgd${STEPS}_${DATASET}_${CLASS_NAME}_${TIMESTAMP}.log"

echo "================================================================================"
echo "          WIDE RESNET (WRN) DEFENSE BENCHMARK PIPELINE"
echo "================================================================================"
echo " Dataset:         ${DATASET^^}"
echo " Model:           WideResNet-50-2 (with Attention-Weighted Pooling)"
echo " Target Class:    ${CLASS_NAME}"
echo " Training Epochs: ${EPOCHS}"
echo " PGD Adv Steps:   ${STEPS}"
echo " Perturbation:    ${EPSILON} (~8/255 Linf)"
echo " Top-k Pooling:   k=${TOP_K} (PatchGuard Appendix G standard)"
echo " Training Log:    ${TRAIN_LOG}"
echo " Timestamp:       ${TIMESTAMP}"
echo "================================================================================"

# ------------------------------------------------------------------------------
# STAGE 1: Adversarial Multi-Task TRADES Training
# ------------------------------------------------------------------------------
echo ""
echo ">>> [STAGE 1/3] Adversarially Training WRN (Logging to ${TRAIN_LOG})..."
python3 -u run_adv_training.py \
    --model_name wrn \
    --dataset "${DATASET}" \
    --class_name "${CLASS_NAME}" \
    --epochs "${EPOCHS}" \
    --train_batch_size "${BATCH_SIZE}" \
    --lr "${LR}" \
    --optimizer sgd \
    --training_mode trades \
    --top_k_patch "${TOP_K}" 2>&1 | tee -a "${TRAIN_LOG}"

# ------------------------------------------------------------------------------
# STAGE 2: Clean Model Evaluation
# ------------------------------------------------------------------------------
echo ""
echo ">>> [STAGE 2/3] Running Clean Model Evaluation (Logging to ${CLEAN_LOG})..."
python3 -u run_eval_clean.py \
    --model_name wrn \
    --dataset "${DATASET}" \
    --class_name "${CLASS_NAME}" \
    --checkpoint_type last \
    --top_k_patch "${TOP_K}" \
    --log_file "${CLEAN_LOG}"

# ------------------------------------------------------------------------------
# STAGE 3: PatchGuard-Aligned Adversarial Evaluation (PGD-1000)
# ------------------------------------------------------------------------------
echo ""
echo ">>> [STAGE 3/3] Running Adversarial Evaluation (PGD-${STEPS}, Linf eps=8/255, Logging to ${ADV_LOG})..."
python3 -u run_eval_adv.py \
    --model_name wrn \
    --dataset "${DATASET}" \
    --class_name "${CLASS_NAME}" \
    --checkpoint_type last \
    --epsilon "${EPSILON}" \
    --steps "${STEPS}" \
    --top_k_patch "${TOP_K}" \
    --log_file "${ADV_LOG}"

echo ""
echo "================================================================================"
echo " WRN PIPELINE COMPLETED SUCCESSFULLY!"
echo " Logs saved to:"
echo "   - Training Log:   ${TRAIN_LOG}"
echo "   - Clean Eval Log: ${CLEAN_LOG}"
echo "   - Adv Eval Log:   ${ADV_LOG}"
echo "================================================================================"
