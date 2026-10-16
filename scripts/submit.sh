#!/usr/bin/env bash
# ==============================================================================
# Submit one SLURM job (same resources as the existing ondemand jobs).
#   scripts/submit.sh <job_name> <hours> <command ...>
# Logs: logs/slurm/<job_name>-<jobid>.out
# Set DRY_RUN=1 to print the sbatch script instead of submitting.
# ==============================================================================
set -euo pipefail
NAME="$1"; HOURS="$2"; shift 2
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "${ROOT}/logs/slurm"
# Branch the job must run on. Hardcoded: all runs must use the loss/eval fix branch.
EXPECT_BRANCH="fix/loss-eval"
# Refuse to submit from the wrong branch (catch the mistake before the job queues).
CUR_BRANCH="$(git -C "${ROOT}" rev-parse --abbrev-ref HEAD)"
if [ "${CUR_BRANCH}" != "${EXPECT_BRANCH}" ]; then
    echo "ERROR: on branch '${CUR_BRANCH}', must submit from '${EXPECT_BRANCH}'. Run: git checkout ${EXPECT_BRANCH}" >&2
    exit 1
fi
SCRIPT=$(cat <<EOF
#!/bin/bash
#SBATCH -c 10
#SBATCH --mem=32G
#SBATCH -p ${PARTITION:-uri-gpu}
#SBATCH -G 1
#SBATCH -t ${HOURS}:00:00
#SBATCH --job-name=${NAME}
#SBATCH -o ${ROOT}/logs/slurm/${NAME}-%j.out
#SBATCH -e ${ROOT}/logs/slurm/${NAME}-%j.err
cd ${ROOT}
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
