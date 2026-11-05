#!/bin/bash
# ==============================================================================
# Train the clean (no adversarial training) PatchGuard model, one partition per job.
# Clean models use exactly PatchGuard's clean loss (the TRADES KL term is off).
#
# Usage (login node):
#   sbatch --export=ALL,PP_DATASET=visa,PART=1 scripts/train_clean.slurm
#
# Env:
#   PP_DATASET     visa | mvtec            (default visa)
#   PART           partition index         (required; each is 2 classes)
#   PP_DATASET_DIR dataset root override   (default patchguard/data/VisA or .../MVTec)
# ==============================================================================
#SBATCH -A pi_csc592_uri_edu
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -p uri-gpu
#SBATCH -G 1
#SBATCH -t 96:00:00
#SBATCH --job-name=trades_clean
#SBATCH -o slurm_trades_clean_%j.out
#SBATCH -e slurm_trades_clean_%j.err
set -eo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../custom_experiments" 2>/dev/null || cd custom_experiments
module load conda/latest
conda activate torch311

: "${PART:?set PART to the partition index, e.g. --export=ALL,PART=1}"

python -u training/train_clean_model.py --part "${PART}"
