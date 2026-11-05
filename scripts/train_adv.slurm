#!/bin/bash
# ==============================================================================
# Train the TRADES adversarial PatchGuard model, one partition (2 classes) per job.
#
# Usage (login node):
#   sbatch --export=ALL,PP_DATASET=visa,PART=1 scripts/train_adv.slurm
#   ...
#   sbatch --export=ALL,PP_DATASET=visa,PART=6 scripts/train_adv.slurm   # VisA: parts 1-6
#   sbatch --export=ALL,PP_DATASET=mvtec,PART=8 scripts/train_adv.slurm  # MVTec: parts 1-8
#
# Env:
#   PP_DATASET     visa | mvtec            (default visa)
#   PART           partition index         (required; each is 2 classes)
#   PP_DATASET_DIR dataset root override   (default patchguard/data/VisA or .../MVTec)
#   BETA           TRADES robust weight    (default 6.0)
#   STEP_TRAIN     training attack steps   (default 50)
# ==============================================================================
#SBATCH -A pi_csc592_uri_edu
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -p uri-gpu
#SBATCH -G 1
#SBATCH -t 96:00:00
#SBATCH --job-name=trades_adv
#SBATCH -o slurm_trades_adv_%j.out
#SBATCH -e slurm_trades_adv_%j.err
set -eo pipefail

ROOT="$(cd "$(dirname "$(scontrol show job "$SLURM_JOB_ID" 2>/dev/null | awk -F= '/Command=/{print $2}' | awk '{print $1}')" 2>/dev/null)/.." 2>/dev/null && pwd || echo .)"
cd "$(dirname "${BASH_SOURCE[0]}")/../custom_experiments" 2>/dev/null || cd custom_experiments
module load conda/latest
conda activate torch311

: "${PART:?set PART to the partition index, e.g. --export=ALL,PART=1}"

python -u training/train_adv_model.py \
    --part "${PART}" \
    --step_train "${STEP_TRAIN:-50}" \
    --epsilon_train 8 \
    --beta "${BETA:-6.0}"
