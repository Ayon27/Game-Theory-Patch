#!/usr/bin/env bash
# ==============================================================================
# DINO pipeline: train (one class or all) -> adversarial evaluation of the EMA weights.
# Usage: ./scripts/run_dino_pipeline.sh [CLASS|all] [EPOCHS] [STEPS]
#   env: RUN_NAME (dino_trades), DATASET (visa)
# ==============================================================================
set -eo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CLASS_NAME="${1:-all}"
EPOCHS="${2:-300}"
STEPS="${3:-100}"
CLASSES="candle capsules cashew chewinggum fryum macaroni1 macaroni2 pcb1 pcb2 pcb3 pcb4 pipe_fryum"
[ "${CLASS_NAME}" != "all" ] && CLASSES="${CLASS_NAME}"

for CLS in ${CLASSES}; do
    bash "${DIR}/train_dino_class.sh" "${CLS}" "${EPOCHS}"
done
bash "${DIR}/eval_adv_dino_all.sh" "${STEPS}" "${DATASET:-visa}" ema strong
