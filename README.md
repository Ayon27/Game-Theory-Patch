# PatchGuard + TRADES

A continuation of Project_Patch (PatchGuard adversarial anomaly detection on VisA / MVTec).
Everything is identical to Project_Patch except the adversarial training loss: PatchGuard's
BCE on attacked images is replaced by original TRADES (Zhang et al., 2019), applied to each
of the 256 per-patch classifiers.

See [README_TRADES.md](README_TRADES.md) for the objective, the files that changed, and how
to run training and evaluation.

## Layout

```
patchguard/            model, data, pseudo-anomalies, PGD attack, TRADES loss (trades.py), train/test
custom_experiments/    training drivers, evaluation attacks (Linf/L2/L1/L0), per-dataset logs
scripts/               SLURM job files (train_adv, train_clean, eval_all)
```

## Quick start (from `custom_experiments/`)

```bash
export PP_DATASET=visa            # or mvtec
python -u training/train_adv_model.py   --part 1    # TRADES model (2 classes)
python -u training/train_clean_model.py --part 1    # clean model
python -u attacks/adv_model/pgd_linf_attack.py      # PGD Linf-1000, etc.
```

Or submit the SLURM jobs in `scripts/` (see each file's header).
