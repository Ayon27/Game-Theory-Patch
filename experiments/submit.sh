#!/usr/bin/env bash
# ==============================================================================
# Submit one SLURM job (same resources as the existing ondemand jobs).
#   experiments/submit.sh <job_name> <hours> <command ...>
# Logs: logs/slurm/<job_name>-<jobid>.out
# Set DRY_RUN=1 to print the sbatch script instead of submitting.
# ==============================================================================
set -euo pipefail
NAME="$1"; HOURS="$2"; shift 2
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "${ROOT}/logs/slurm"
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
module load conda/latest
conda activate torch311
$(printf '%q ' "$@")
EOF
)
if [ "${DRY_RUN:-0}" = "1" ]; then echo "${SCRIPT}"; else echo "${SCRIPT}" | sbatch; fi
