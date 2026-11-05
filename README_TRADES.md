# PatchGuard + TRADES

Continuation of Project_Patch. Everything is identical (model, data, pseudo-anomalies,
optimizer, schedule, regularizer, evaluation attacks) except the adversarial training loss:
PatchGuard's BCE on attacked images is replaced by original TRADES (Zhang et al., 2019),
applied to each of the 256 patch classifiers.

```
L = sum_j BCE(s_j(x), m_j) + R_attn(x)                                    (natural, PatchGuard's clean loss)
  + beta * sum_j KL( Bern(sig s_j(x)) || Bern(sig s_j(x_adv)) ) + R_attn(x_adv)   (robust)
```

- Sums over patches, mean over images (PatchGuard's reduction), computed separately for the
  normal and the pseudo-anomalous half of each batch, as in Project_Patch.
- `x_adv`: TRADES inner maximization of the summed KL, eval mode, start `x + 0.001 * N(0, I)`,
  signed steps `alpha = 2.5 * eps / steps`, eps = 8/255, 50 steps (Project_Patch's budget).
- `beta = 6.0` by default (`--beta`). The clean side of the KL is not detached.
- Clean models (`--no_adv_train`) use exactly PatchGuard's clean loss.

Code: `patchguard/trades.py` (new), `patchguard/train_model.py` (train step), `patchguard/main.py`
(`--beta`). Checkpoints keep PatchGuard's names (`patchguard_<dataset>_<class>.pth`) and state-dict
format, so they load in Project_Patch and vice versa.

## Run (from `custom_experiments/`)

```bash
export PP_DATASET=visa            # or mvtec
# export PP_DATASET_DIR=/path/to/VisA   # default: patchguard/data/VisA (or MVTec)

python -u training/train_adv_model.py --part 1      # TRADES model, classes of partition 1
python -u training/train_clean_model.py --part 1    # clean model
python -u attacks/adv_model/apgd_l1_attack.py       # any evaluation script, as in Project_Patch
```

Logs: `custom_experiments/logs/<dataset>/`. Per-epoch loss components (natural, kl, reg_adv)
are appended to `patchguard/loss_log.txt`. SLURM templates: `custom_experiments/sbatch_configs.txt`.
