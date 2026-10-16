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
```

`x_adv` comes from `--inner_obj`: `kl` (TRADES), `threat` (detection + flip attack objectives),
or `kl+threat` (per-sample L1-normalized sum). The clean side of the KL is not detached
(TRADES / DM-AT); `--detach_clean_target` ablates this. The reported detection score is
the mean of the top-k patch logits (k=5); the image head is auxiliary.

## Evaluation (run_eval_adv.py)

Image AUROC is reported under the **detection** attack (on the reported score); pixel AUROC
under PatchGuard's **flip** attack. Protocols: `pg` (their exact PGD) and `strong`
(random start, restarts, best iterate). Attacks: PGD, APGD, Square (black-box). Sanity
flags: perturbation budget, adversarial > clean, objective monotone in steps.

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
python run_eval_adv.py --run_name v0_noreg --model_name dino --class_name all
python tools/summarize_results.py <tag> [<tag> ...]

# Experiment launchers (SLURM; DRY_RUN=1 to preview)
experiments/phase1_baseline_eval.sh
experiments/phase4_ablations.sh R1 R2 R3a R3b R3c B2
experiments/phase5_final.sh train "<chosen flags>" ; experiments/phase5_final.sh eval

# Tests
python tests/test_pipeline.py
```

`checkpoints/runs/v0_noreg/` holds the pre-fix checkpoints (attention regularizer was
inactive due to a bug, i.e. the alpha = 0 ablation). PatchGuard weights live in
`checkpoints/baselines/patchguard/`.

Generated normals (`--aux_data_path`, `--aux_fraction`) must pass
`python -m datasets.aux_normals --pool <path> --class_name <cls>`; the existing pool in
`data/diffusion_data` does not.
