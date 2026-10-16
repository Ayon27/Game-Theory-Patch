#!/usr/bin/env bash
# ==============================================================================
# Adversarial evaluation of a finished run on all classes.
# Image AUROC under the detection attack, pixel AUROC under PatchGuard's flip attack.
#
# Usage: ./scripts/eval_adv_dino_all.sh [STEPS] [DATASET] [WHICH] [PROTOCOL]
#   STEPS 100 | DATASET visa | WHICH ema|last | PROTOCOL strong|pg
#   env: RUN_NAME (default dino_trades), RESTARTS (2), ATTACKS ("pgd apgd"),
#        SOURCE ("--baseline patchguard" to evaluate PatchGuard's weights instead)
# Results: results/<tag>/<class>.json; table: python tools/summarize_results.py <tag>
# ==============================================================================
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if [ "${CONDA_DEFAULT_ENV:-}" != "torch311" ]; then
    command -v module &> /dev/null && module load conda/latest 2>/dev/null || true
    source /work/pi_kaleel_mahmood_uri_edu/syed_uri/.conda/envs/torch311/bin/activate 2>/dev/null \
        || { eval "$(conda shell.bash hook 2>/dev/null)"; conda activate torch311; }
fi

STEPS="${1:-100}"
DATASET="${2:-visa}"
WHICH="${3:-ema}"
PROTOCOL="${4:-strong}"
RUN_NAME="${RUN_NAME:-dino_trades}"
SOURCE="${SOURCE:---run_name ${RUN_NAME} --which ${WHICH}}"
TAG="$(echo "${SOURCE}" | awk '{print $2}')_${PROTOCOL}${STEPS}"

python3 -u run_eval_adv.py ${SOURCE} --model_name dino --dataset "${DATASET}" --class_name all \
    --protocol "${PROTOCOL}" --steps "${STEPS}" --restarts "${RESTARTS:-2}" \
    --attacks ${ATTACKS:-pgd apgd} --monotonic_check --top_k_patch 5 --tag "${TAG}"
python3 tools/summarize_results.py "${TAG}"
