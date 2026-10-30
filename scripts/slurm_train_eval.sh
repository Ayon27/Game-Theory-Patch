#!/usr/bin/env bash
# ==============================================================================
# Submit 24 SLURM jobs: 12 VisA classes x {trades, ramp}, one GPU each.
# Each job (A100, 72 h): train (300 epochs, ranking loss on) -> PGD-50 eval -> PGD-1000 eval.
#
# Usage (login node):   bash scripts/slurm_train_eval.sh
# Preview only:         DRY_RUN=1 bash scripts/slurm_train_eval.sh
#
# Outputs:
#   checkpoints/runs/dino_<mode>/visa_<class>/      trained weights (ema.pth is evaluated)
#   results/dino_<mode>_pgd50/<class>.json           PGD-50 results
#   results/dino_<mode>_pgd1000/<class>.json         PGD-1000 results
#   logs/slurm/<mode>_<class>-<jobid>.out            job output
# Summary afterwards:   python tools/summarize_results.py --write dino_trades_pgd50 dino_trades_pgd1000 \
#                           dino_ramp_pgd50 dino_ramp_pgd1000
# ==============================================================================
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CLASSES=(candle capsules cashew chewinggum fryum macaroni1 macaroni2 pcb1 pcb2 pcb3 pcb4 pipe_fryum)
MODES=(trades ramp)
mkdir -p "${ROOT}/logs/slurm"

for MODE in "${MODES[@]}"; do
    for CLS in "${CLASSES[@]}"; do
        RUN="dino_${MODE}"
        JOB=$(cat <<EOF
#!/bin/bash
#SBATCH -p uri-gpu
#SBATCH -G 1
#SBATCH -c 10
#SBATCH --mem=32G
#SBATCH -t 72:00:00
#SBATCH --constraint=a100
#SBATCH -J ${MODE}_${CLS}
#SBATCH -o ${ROOT}/logs/slurm/%x-%j.out
set -eo pipefail
cd ${ROOT}
module load conda/latest
conda activate torch311

# 1) train
TRAINING_MODE=${MODE} RUN_NAME=${RUN} RAMP_INNER_OBJ=threat RANK_WEIGHT=1 INNER_OBJ=kl+detection bash scripts/train_dino_class.sh ${CLS} 300

# 2) evaluate the EMA weights with PGD-50 and PGD-1000 (L-inf, eps 8/255)
for STEPS in 50 1000; do
    python3 -u run_eval_adv.py --model_name dino --run_name ${RUN} --which ema --dataset visa \\
        --classes ${CLS} --protocol pg --steps \${STEPS} --attacks pgd --top_k_patch 5 \\
        --tag ${RUN}_pgd\${STEPS}
done
EOF
)
        if [ "${DRY_RUN:-0}" = "1" ]; then
            echo "${JOB}"; echo "----"
        else
            echo "${JOB}" | sbatch
        fi
    done
done
echo "Submitted $(( ${#MODES[@]} * ${#CLASSES[@]} )) jobs. Watch: squeue -u \$USER"
