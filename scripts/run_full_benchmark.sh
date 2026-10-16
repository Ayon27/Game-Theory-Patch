#!/usr/bin/env bash
# ==============================================================================
# Full Benchmark Runner: WRN + DINO (Train -> Clean Eval -> Adv PGD-1000)
# ==============================================================================
# Usage:
#   ./scripts/run_full_benchmark.sh [MODEL: wrn|dino|all] [CLASS: all|candle|...] [EPOCHS: 100] [STEPS: 1000]
#
# Examples:
#   ./scripts/run_full_benchmark.sh all all 100 1000      # Full benchmark: all models, all 12 classes
#   ./scripts/run_full_benchmark.sh all candle 100 1000   # Quick test on candle class for both models
#   ./scripts/run_full_benchmark.sh wrn candle 100 1000   # WRN only on candle
#   ./scripts/run_full_benchmark.sh dino candle 100 1000  # DINO only on candle
# ==============================================================================

set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL="${1:-all}"
CLASS="${2:-all}"
EPOCHS="${3:-100}"
STEPS="${4:-1000}"

echo "================================================================================"
echo "          COMPREHENSIVE ADVERSARIAL DEFENSE BENCHMARK SUITE"
echo "================================================================================"
echo " Model(s):      ${MODEL^^}"
echo " Class:         ${CLASS}"
echo " Epochs:        ${EPOCHS}"
echo " PGD Steps:     ${STEPS}"
echo " Attack Budget: 8/255 Linf (PatchGuard standard)"
echo "================================================================================"

if [ "${MODEL}" == "wrn" ] || [ "${MODEL}" == "all" ]; then
    echo ""
    echo "================================================================================"
    echo ">>> EXECUTING WRN PIPELINE (Attention-Weighted Pooling)..."
    echo "================================================================================"
    bash "${SCRIPT_DIR}/run_wrn_pipeline.sh" "${CLASS}" "${EPOCHS}" "${STEPS}"
fi

if [ "${MODEL}" == "dino" ] || [ "${MODEL}" == "all" ]; then
    echo ""
    echo "================================================================================"
    echo ">>> EXECUTING DINO PIPELINE (Attention Uniformity Regularization)..."
    echo "================================================================================"
    bash "${SCRIPT_DIR}/run_dino_pipeline.sh" "${CLASS}" "${EPOCHS}" "${STEPS}"
fi

echo ""
echo "================================================================================"
echo " ALL BENCHMARK RUNS FINISHED SUCCESSFULLY!"
echo " Check logs/ directory for generated training and evaluation logs."
echo "================================================================================"
