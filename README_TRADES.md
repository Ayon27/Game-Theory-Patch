# PatchGuard + TRADES (Multi-Norm Defense: L_inf & L_2)

Continuation of Project_Patch. Everything is identical (model, data, pseudo-anomalies,
optimizer, schedule, regularizer, evaluation attacks) except the adversarial training loss:
PatchGuard's BCE on attacked images is replaced by original TRADES (Zhang et al., 2019),
applied to each of the 256 patch classifiers.

```
L = sum_j BCE(s_j(x), m_j) + R_attn(x)                                    (natural, PatchGuard's clean loss)
  + beta * sum_j KL( Bern(sig s_j(x)) || Bern(sig s_j(x_adv)) ) + R_attn(x_adv)   (robust)
```

- Sums over patches, mean over images (PatchGuard's reduction), computed separately for the
  normal and the pseudo-anomalous half of each batch.
- **Threat Models**:
  - **L_inf**: Signed gradient steps `alpha = 2.5 * eps / steps`, eps = 8/255, 50 steps.
  - **L_2**: Normalized gradient steps `alpha = 2.5 * eps / steps`, eps = 1.5, 50 steps, with Euclidean ball projection.
- `beta = 6.0` by default (`--beta`). The clean side of the KL is not detached.
- Checkpoints are saved dynamically to:
  - `custom_experiments/checkpoints/adversarial/trades/` (for Linf)
  - `custom_experiments/checkpoints/adversarial/trades_l2_eps<eps>/` (for L2, e.g. `trades_l2_eps1.5/`, `trades_l2_eps2.0/`, `trades_l2_eps3.0/`)
  - Checkpoint filenames: `patchguard_<dataset>_<class>_eps<eps>.pth` (and linked to `patchguard_<dataset>_<class>.pth`)

## Training & Switching Norms

### 1. Single Command / Local Run (from `custom_experiments/`)

```bash
export PP_DATASET=visa            # or mvtec

# Train TRADES with any custom L2 epsilon (e.g. eps=1.5, 2.0, 3.0):
python -u training/train_adv_model.py --method trades_l2 --eps 1.5 --classes candle
python -u training/train_adv_model.py --method trades_l2 --eps 3.0 --classes candle

# Or with explicit --eps_l2:
python -u training/train_adv_model.py --eps_l2 3.0 --classes candle

# Evaluate trained models across 5 attacks:
python -u attacks/evaluate.py --model trades_l2 --eps_l2 1.5 --classes candle --attack all
python -u attacks/evaluate.py --model trades_l2 --eps_l2 3.0 --classes candle --attack all
```

### 2. Generate Final 3-Table Results CSV

Once evaluations finish, generate the standardized 3-table comparison report matching `results/results_visa_trades.csv`:

```bash
python custom_experiments/utils/generate_results_csv.py --model trades_l2 --eps_l2 1.5 --dataset visa
python custom_experiments/utils/generate_results_csv.py --model trades_l2 --eps_l2 3.0 --dataset visa
# Generates results/results_visa_trades_l2_eps1.5.csv, results/results_visa_trades_l2_eps3.0.csv, etc.
```
