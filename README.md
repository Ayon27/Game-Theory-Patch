# Game-Theory-Patch

Adversarially robust anomaly detection and localization on VisA / MVTec with a multi-task
TRADES objective, compared against PatchGuard (Nafez et al., CVPR 2025).

## Objective (training/losses.py)

```
L = L_clean + beta * L_robust + alpha * R_attn

L_clean  = w_img * SmoothCE(z(x), y) + wBCE(s(x), m)
L_robust = lambda_img   * KL(softmax z(x) || softmax z(x_adv))
         + lambda_patch * mean_j KL(Bern(sig s_j(x)) || Bern(sig s_j(x_adv)))
         + lambda_score * KL(Bern(sig S(x)) || Bern(sig S(x_adv))),   S = mean top-k patch logits
R_attn   = attention-degree regularizer on the clean forward (--reg_type, default kl_uniform)

optional (off by default):
  + rank_weight    * mean_{i normal, j anomalous} softplus(S(x_i_adv) - S(x_j_adv) + rank_margin)
  + adv_bce_weight * wBCE(s(x_adv), m)
```

The ranking term is a pairwise AUROC surrogate on the raw attacked detection score. The KL and
BCE terms work on sigmoid(s), which is near 0 for every normal patch, so they barely penalize an
attack that moves a normal image's score from -10 to -3; the ranking term does. It needs normal
and pseudo-anomalous images in one batch, so with `--rank_weight > 0` each step runs one joint
batch of 2B images (same average loss as the two half-weighted branches, about twice the memory).
Pair it with a training attack on the detection score (`--inner_obj kl+detection` or `kl+threat`).
Training logs `clean_pair_auroc` and `adv_pair_auroc`: the batch AUROC of the detection score
on training images, clean and under the training attack.

`x_adv` comes from `--inner_obj`: `kl` (TRADES), `threat` (detection + flip attack objectives),
or `kl+threat` (per-sample L1-normalized sum). The inner maximization runs in eval mode
(no dropout, as in TRADES); `--inner_train_mode` restores the old train-mode attack. The clean
side of the KL is not detached (TRADES / DM-AT); `--detach_clean_target` ablates this for both
`trades` and `ramp`. The reported detection score is the mean of the top-k patch logits (k=5);
the image head is auxiliary.

`R_attn` with the default `kl_uniform` is PatchGuard's code exactly, and it is tiny
(~1e-4, about 1% of the patch-BCE gradient or less). `--reg_type kl_uniform_row` is the per-row
KL (256x larger). No claim about the regularizer is supported until the `REG_ALPHA=0` ablation is run.

DINO options: `--dino_freeze none|embed|backbone` (default `embed`: patch and position
embeddings frozen when pretrained), `--no-pretrained` (from scratch, as PatchGuard), and
`--dino_hf_path` (register variants such as `vit_small_patch14_reg4_dinov2.lvd142m` work).

`--class_adaptive_beta` uses a beta table tuned on test results; it is off by default and
should stay off for reported numbers. In `ramp` mode the robust weight is `--ramp_beta`.

## Evaluation (run_eval_adv.py)

Image AUROC is reported under the **detection** attack (on the reported score); pixel AUROC
under PatchGuard's **flip** attack. Protocols: `pg` (PatchGuard's PGD settings: no random
start, step 2.5 eps/T, last iterate) and `strong` (random start, restarts, best iterate).
PatchGuard's paper scores image AUROC under its flip-style attack, which is much weaker on the
detection score, so compare against PatchGuard only by running their weights through
`run_eval_adv.py --baseline patchguard` (their weights, our attacks). Attacks: PGD, APGD, Square (black-box). L1 attacks use sparse
SLIDE steps with an exact L1-ball projection. Sanity flags: perturbation budget,
adversarial > clean, objective monotone in steps.

`results/<tag>/summary.json` is rebuilt from every per-class file in the directory after each
class finishes (per-class jobs share the directory). `python tools/summarize_results.py --write <tag>`
rebuilds it on demand.

## Commands

```bash
# Train (writes checkpoints/runs/<run_name>/<dataset>_<class>/{last,ema}.pth, config.json, DONE)
python run_adv_training.py --model_name dino --class_name capsules --epochs 100 --optimizer adamw \
    --lr 4e-5 --beta 2.0 --inner_obj kl+threat --lambda_img 0.25 --lambda_score 1 --run_name dev

# PatchGuard recipe in our code (baseline)
python run_adv_training.py --model_name dino --class_name capsules --training_mode patchguard --run_name B2

# Evaluate a finished run, PatchGuard's released weights, or the pre-fix ablation
python run_eval_adv.py --run_name dev --which ema --model_name dino --classes capsules --protocol strong --steps 100 --restarts 2
python run_eval_adv.py --baseline patchguard --class_name all --protocol pg --steps 1000
python tools/summarize_results.py [--write] <tag> [<tag> ...]

# SLURM: 12 VisA classes x {trades, ramp}, one A100 job each (72 h): train -> PGD-50 -> PGD-1000
bash scripts/slurm_train_eval.sh            # DRY_RUN=1 to preview

# Tests
python tests/test_pipeline.py
```

`--baseline patchguard` expects PatchGuard's released weights at
`checkpoints/baselines/patchguard/patchguard_<dataset>_<class>.pth`
(from rohban-lab/PatchGuard `download_weight.py`).

Runs in `checkpoints/runs/dino_trades` and `dino_ramp_threat` predate the fixes above:
`dino_trades` used the test-tuned `--class_adaptive_beta` and `--detach_clean_target`;
`dino_ramp_threat` trained with beta=2 (not `ramp_beta`=6) and a dense, non-sparse L1 attack;
both ran the inner maximization in train mode.

Generated normals (`--aux_data_path`, `--aux_fraction`) must pass
`python -m datasets.aux_normals --pool <path> --class_name <cls>`; the existing pool in
`data/diffusion_data` does not.
