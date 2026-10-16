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
TRAINING_MODE="${TRAINING_MODE:-trades}"
RUN_NAME="${RUN_NAME:-dino_${TRAINING_MODE}}"
STEP_TRAIN="${STEP_TRAIN:-50}"
CLASS_ADAPTIVE_BETA="${CLASS_ADAPTIVE_BETA:-1}"
DETACH_CLEAN="${DETACH_CLEAN:-1}"

# Construct default EXTRA_ARGS based on training mode
EXTRA_FLAGS=()
if [ "${TRAINING_MODE}" = "trades" ]; then
    if [ "${CLASS_ADAPTIVE_BETA}" = "1" ]; then
        EXTRA_FLAGS+=("--class_adaptive_beta")
    fi
    if [ "${DETACH_CLEAN}" = "1" ]; then
        EXTRA_FLAGS+=("--detach_clean_target")
    fi
elif [ "${TRAINING_MODE}" = "ramp" ]; then
    if [ -n "${RAMP_INNER_OBJ:-}" ]; then
        EXTRA_FLAGS+=("--ramp_inner_obj" "${RAMP_INNER_OBJ}")
    fi
fi

# Append any user-provided EXTRA_ARGS
if [ -n "${EXTRA_ARGS:-}" ]; then
    EXTRA_FLAGS+=("${EXTRA_ARGS}")
fi
COMBINED_EXTRA_ARGS="${EXTRA_FLAGS[*]:-}"

CLASSES=("$@")
[ ${#CLASSES[@]} -eq 0 ] && CLASSES=(candle capsules cashew chewinggum fryum macaroni1 macaroni2 pcb1 pcb2 pcb3 pcb4 pipe_fryum)

# Drop a marker so the log dir is self-identifying with all run configurations.
if [ "${DRY_RUN:-0}" != "1" ]; then
    mkdir -p "logs/${RUN_NAME}"
    { echo "run_name:            ${RUN_NAME}";
      echo "training_mode:       ${TRAINING_MODE}";
      echo "step_train:          ${STEP_TRAIN}";
      if [ "${TRAINING_MODE}" = "ramp" ]; then
          echo "ramp_inner_obj:      ${RAMP_INNER_OBJ:-ce}";
      else
          echo "class_adaptive_beta: ${CLASS_ADAPTIVE_BETA}";
          echo "detach_clean_target: ${DETACH_CLEAN}";
      fi
      echo "extra_args:          ${COMBINED_EXTRA_ARGS}";
      echo "created:             $(date)";
      echo "branch:              $(git rev-parse --abbrev-ref HEAD)";
      echo "commit:              $(git rev-parse --short HEAD)";
      echo "epochs:              ${EPOCHS}";
      echo "classes:             ${CLASSES[*]}";
    } > "logs/${RUN_NAME}/RUN_INFO.txt"
fi

for CLS in "${CLASSES[@]}"; do
    RUN_NAME="${RUN_NAME}" TRAINING_MODE="${TRAINING_MODE}" STEP_TRAIN="${STEP_TRAIN}" \
        SKIP_EXISTING="${SKIP_EXISTING:-0}" EXTRA_ARGS="${COMBINED_EXTRA_ARGS}" \
        scripts/submit.sh "te_${RUN_NAME}_${CLS}" "${HOURS}" \
        ./scripts/train_eval_class.sh "${CLS}" "${EPOCHS}"
done
echo "Submitted ${#CLASSES[@]} job(s). Watch: squeue -u \$USER | grep te_${RUN_NAME}"
