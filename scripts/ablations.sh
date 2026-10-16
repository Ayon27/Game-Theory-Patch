#!/usr/bin/env bash
# Ablations on capsules, fryum, candle, macaroni2 (100 epochs, seed 0).
# Each run trains, then evaluates with strong PGD-100 (detection + flip) after DONE exists.
# Usage: scripts/ablations.sh [RUN_ID ...]      e.g. R1 R2   (default: all)
#        DRY_RUN=1 scripts/ablations.sh R2       to preview
#
# Selection rule (fixed in advance): maximize mean over dev classes of
#   (robust image AUROC + robust pixel AUROC) / 2, subject to a mean clean-image AUROC
#   drop <= 3 points vs R1.  Pick the config, then run scripts/final_runs.sh.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
S=scripts/submit.sh
DEV="capsules fryum candle macaroni2"
COMMON="--model_name dino --epochs 100 --train_batch_size 32 --optimizer adamw --lr 4e-5 --seed 0 --beta 2.0"

declare -A R
R[R1]="--training_mode trades --inner_obj kl --lambda_img 1 --lambda_score 0 --use_attention_reg --reg_type kl_uniform --anomaly_gen legacy --no-ema"
R[R2]="--training_mode trades --inner_obj kl+threat --lambda_img 1 --lambda_score 0 --use_attention_reg --anomaly_gen legacy --no-ema"
R[R3a]="--training_mode trades --inner_obj kl+threat --use_attention_reg --anomaly_gen legacy --no-ema --lambda_img 0 --lambda_score 1"
R[R3b]="--training_mode trades --inner_obj kl+threat --use_attention_reg --anomaly_gen legacy --no-ema --lambda_img 0.25 --lambda_score 1"
R[R3c]="--training_mode trades --inner_obj kl+threat --use_attention_reg --anomaly_gen legacy --no-ema --lambda_img 1 --lambda_score 1"
# R4-R7 build on the best R3 variant: edit BEST below after R3 finishes.
BEST="--training_mode trades --inner_obj kl+threat --use_attention_reg --lambda_img 0.25 --lambda_score 1"
R[R4]="$BEST --anomaly_gen fgaware --no-ema"
R[R5]="$BEST --anomaly_gen fgaware --ema"
R[R6]="$BEST --anomaly_gen fgaware --ema --detach_clean_target"
R[R7b1]="$BEST --anomaly_gen fgaware --ema --beta 1.0"
R[R7b4]="$BEST --anomaly_gen fgaware --ema --beta 4.0"
R[R7b8]="$BEST --anomaly_gen fgaware --ema --beta 8.0"
# Baselines: PatchGuard recipe in our code (pretrained DINOv2 init, and from scratch with their schedule)
R[B2]="--training_mode patchguard --use_attention_reg --reg_type kl_uniform --anomaly_gen fgaware --ema"
R[B3]="--training_mode patchguard --use_attention_reg --reg_type kl_uniform --anomaly_gen fgaware --no-ema --no-pretrained --lr 8e-4 --lr_min_factor 0.0125 --train_batch_size 16"

IDS=("$@"); [ ${#IDS[@]} -eq 0 ] && IDS=(R1 R2 R3a R3b R3c R4 R5 R6 R7b1 R7b4 R7b8 B2 B3)
for ID in "${IDS[@]}"; do
  for CLS in $DEV; do
    WHICH=last; [[ "${R[$ID]}" == *"--ema"* && "${R[$ID]}" != *"--no-ema"* ]] && WHICH=ema
    $S "p4_${ID}_${CLS}" 48 bash -c "python3 -u run_adv_training.py $COMMON ${R[$ID]} --class_name $CLS --run_name dev_${ID} && \
python3 -u run_eval_adv.py --run_name dev_${ID} --which ${WHICH} --model_name dino --classes $CLS \
  --protocol strong --steps 100 --restarts 2 --monotonic_check --tag p4_dev_${ID}_strong100"
  done
done
