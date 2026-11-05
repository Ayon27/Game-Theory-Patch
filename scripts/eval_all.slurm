#!/bin/bash
# ==============================================================================
# Run every evaluation attack on the TRADES adversarial model and the clean model.
# Each attack script loops over all classes of PP_DATASET and also records the
# clean-image AUROC, so this one job reproduces the full Project_Patch table.
#
# Usage (login node):
#   sbatch --export=ALL,PP_DATASET=visa scripts/eval_all.slurm
#
# Env:
#   PP_DATASET     visa | mvtec            (default visa)
#   PP_DATASET_DIR dataset root override   (default patchguard/data/VisA or .../MVTec)
# ==============================================================================
#SBATCH -A pi_csc592_uri_edu
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -p uri-gpu
#SBATCH -G 1
#SBATCH -t 96:00:00
#SBATCH --job-name=trades_eval
#SBATCH -o slurm_trades_eval_%j.out
#SBATCH -e slurm_trades_eval_%j.err
set -eo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../custom_experiments" 2>/dev/null || cd custom_experiments
module load conda/latest
conda activate torch311

# Adversarial (TRADES) model: PGD Linf-1000, APGD Linf/L2/L1, PGD L0
python -u attacks/adv_model/pgd_linf_attack.py
python -u attacks/adv_model/apgd_linf_attack.py
python -u attacks/adv_model/apgd_l2_attack.py
python -u attacks/adv_model/apgd_l1_attack.py
python -u attacks/adv_model/pgd_l0_attack.py

# Clean model: same five attacks
python -u attacks/clean_model/pgd_linf_attack.py
python -u attacks/clean_model/apgd_linf_attack.py
python -u attacks/clean_model/apgd_l2_attack.py
python -u attacks/clean_model/apgd_l1_attack.py
python -u attacks/clean_model/pgd_l0_attack.py
