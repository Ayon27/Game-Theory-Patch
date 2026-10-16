#!/usr/bin/env bash
# ==============================================================================
# Clean Evaluation of DINO Checkpoints Across ALL Classes in One Pass
# ==============================================================================
# Usage:
#   ./scripts/eval_clean_dino_all.sh [DATASET] [CHECKPOINT_TYPE]
#
# Examples:
#   ./scripts/eval_clean_dino_all.sh          # Default: visa, last checkpoints
#   ./scripts/eval_clean_dino_all.sh visa last
# ==============================================================================

set -eo pipefail

# Ensure conda environment is activated
if [ -z "${CONDA_DEFAULT_ENV:-}" ] || [ "${CONDA_DEFAULT_ENV}" != "torch311" ]; then
    echo "[SETUP] Activating torch311 conda environment..."
    if command -v module &> /dev/null; then
        module load conda/latest 2>/dev/null || true
    fi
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

DATASET="${1:-${DATASET:-visa}}"
CHECKPOINT_TYPE="${2:-last}"
TOP_K="${TOP_K:-5}"
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")

mkdir -p logs

CLEAN_LOG="logs/eval_clean_dino_${DATASET}_all_${TIMESTAMP}.log"

echo "================================================================================"
echo "          DINO ViT-S/16 CLEAN BENCHMARK: ALL CLASSES (ONE PASS)"
echo "================================================================================"
echo " Dataset:         ${DATASET^^}"
echo " Model:           DINO ViT-Small/16"
echo " Checkpoint Type: ${CHECKPOINT_TYPE}"
echo " Target Classes:  ALL 12 CLASSES"
echo " Top-k Pooling:   k=${TOP_K} (PatchGuard standard)"
echo " Evaluation Log:  ${CLEAN_LOG}"
echo " Timestamp:       ${TIMESTAMP}"
echo "================================================================================"

echo ""
echo ">>> Running Clean Evaluation on all classes (Logging to ${CLEAN_LOG})..."
python3 -u run_eval_clean.py \
    --model_name dino \
    --dataset "${DATASET}" \
    --class_name all \
    --checkpoint_type "${CHECKPOINT_TYPE}" \
    --top_k_patch "${TOP_K}" \
    --log_file "${CLEAN_LOG}"

echo ""
echo "================================================================================"
echo " DINO CLEAN EVALUATION FINISHED!"
echo " Log saved to: ${CLEAN_LOG}"
echo "================================================================================"
