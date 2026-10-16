#!/usr/bin/env bash
# Phase 5: full runs (12 classes) and the final attack suite.
#   experiments/phase5_final.sh train  "<chosen trades flags>"   -> ours x 3 seeds + B2 x 1 seed
#   experiments/phase5_final.sh eval                              -> final suite on every finished run
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
S=experiments/submit.sh
CLASSES="candle capsules cashew chewinggum fryum macaroni1 macaroni2 pcb1 pcb2 pcb3 pcb4 pipe_fryum"
COMMON="--model_name dino --epochs 300 --train_batch_size 32 --optimizer adamw --lr 4e-5"
B2="--training_mode patchguard --use_attention_reg --reg_type kl_uniform --anomaly_gen fgaware --ema --seed 0"

case "${1:-}" in
  train)
    OURS="${2:?pass the chosen trades flags from Phase 4}"
    for CLS in $CLASSES; do
      for SEED in 0 1 2; do
        $S "p5_ours_s${SEED}_${CLS}" 96 python3 -u run_adv_training.py $COMMON $OURS --seed $SEED \
            --class_name $CLS --run_name final_ours_s${SEED}
      done
      $S "p5_B2_${CLS}" 96 python3 -u run_adv_training.py $COMMON $B2 --class_name $CLS --run_name final_B2
    done ;;
  eval)
    SOURCES=("--run_name final_ours_s0 --which ema" "--run_name final_ours_s1 --which ema"
             "--run_name final_ours_s2 --which ema" "--run_name final_B2 --which ema"
             "--run_name v0_noreg" "--baseline patchguard")
    for SRC in "${SOURCES[@]}"; do
      TAG=$(echo "$SRC" | awk '{print $2}')
      for CLS in $CLASSES; do
        $S "p5e_${TAG}_${CLS}_pg" 24 python3 -u run_eval_adv.py $SRC --model_name dino --classes $CLS \
            --protocol pg --steps 1000 --tag "p5_${TAG}_pg1000"
        $S "p5e_${TAG}_${CLS}_st" 24 python3 -u run_eval_adv.py $SRC --model_name dino --classes $CLS \
            --protocol strong --steps 100 --restarts 5 --attacks pgd apgd --apgd_iters 100 \
            --monotonic_check --tag "p5_${TAG}_strong100r5_apgd"
      done
      $S "p5e_${TAG}_square" 48 python3 -u run_eval_adv.py $SRC --model_name dino \
          --classes capsules fryum candle macaroni2 --attacks square --square_queries 5000 --tag "p5_${TAG}_square"
    done ;;
  *) echo "usage: $0 train \"<flags>\" | eval"; exit 1 ;;
esac
