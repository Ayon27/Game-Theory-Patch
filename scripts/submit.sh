#!/usr/bin/env bash
# ==============================================================================
# Submit one SLURM job (same resources as the existing ondemand jobs).
#   scripts/submit.sh <job_name> <hours> <command ...>
# Logs: logs/<RUN_NAME>/slurm/<job_name>-<jobid>.out  (or logs/slurm/ if RUN_NAME unset)
# Set DRY_RUN=1 to print the sbatch script instead of submitting.
# ==============================================================================
set -euo pipefail
NAME="$1"; HOURS="$2"; shift 2
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# SLURM stdout/stderr go under logs/<RUN_NAME>/slurm/ when RUN_NAME is set, else logs/slurm/.
SLURM_LOGDIR="${ROOT}/logs/${RUN_NAME:+${RUN_NAME}/}slurm"
mkdir -p "${SLURM_LOGDIR}"
# Branch the job must run on. Hardcoded: all runs must use the loss/eval fix branch.
EXPECT_BRANCH="fix/loss-eval"
# Ensure the working tree is on EXPECT_BRANCH, switching to it if needed.
CUR_BRANCH="$(git -C "${ROOT}" rev-parse --abbrev-ref HEAD)"
if [ "${CUR_BRANCH}" != "${EXPECT_BRANCH}" ]; then
    # A switch with uncommitted changes would be unsafe (silent carry-over / abort), so refuse.
    if [ -n "$(git -C "${ROOT}" status --porcelain)" ]; then
        echo "ERROR: on branch '${CUR_BRANCH}' with uncommitted changes; cannot switch to '${EXPECT_BRANCH}'." >&2
        echo "       Commit or stash first, then re-run." >&2
        exit 1
    fi
    echo "[submit.sh] switching branch '${CUR_BRANCH}' -> '${EXPECT_BRANCH}'"
    git -C "${ROOT}" checkout "${EXPECT_BRANCH}"
fi
SCRIPT=$(cat <<EOF
#!/bin/bash
#SBATCH -c 10
#SBATCH --mem=32G
#SBATCH -p ${PARTITION:-uri-gpu}
#SBATCH -G 1
#SBATCH -t ${HOURS}:00:00
#SBATCH --job-name=${NAME}
#SBATCH -o ${SLURM_LOGDIR}/${NAME}-%j.out
#SBATCH -e ${SLURM_LOGDIR}/${NAME}-%j.err
cd ${ROOT}
$(for v in RUN_NAME DATASET WHICH EPOCHS CLASSES SKIP_EXISTING EXTRA_ARGS PARTITION; do
    [ -n "${!v+x}" ] && printf 'export %s=%q\n' "$v" "${!v}"
  done)
# Fail loudly if the working tree is not on the branch this job was submitted from.
CUR=\$(git rev-parse --abbrev-ref HEAD)
if [ "\$CUR" != "${EXPECT_BRANCH}" ]; then
    echo "FATAL: on branch '\$CUR' but job expects '${EXPECT_BRANCH}'. Refusing to run." >&2
    exit 1
fi
echo "[submit.sh] branch=\$CUR commit=\$(git rev-parse --short HEAD) at \$(date)"
module load conda/latest
conda activate torch311
$(printf '%q ' "$@")
EOF
)
if [ "${DRY_RUN:-0}" = "1" ]; then echo "${SCRIPT}"; else echo "${SCRIPT}" | sbatch; fi
