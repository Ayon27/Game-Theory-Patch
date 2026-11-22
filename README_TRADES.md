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
- Checkpoints are saved to:
  - `custom_experiments/checkpoints/adversarial/trades/` (for Linf)
  - `custom_experiments/checkpoints/adversarial/trades_l2/` (for L2)

## Training & Switching Norms

### 1. Single Command / Local Run (from `custom_experiments/`)

```bash
export PP_DATASET=visa            # or mvtec

# Train TRADES with L_2 norm (eps=1.5, 50 steps):
python -u training/train_adv_model.py --method trades_l2 --classes candle
# or equivalently:
python -u training/train_adv_model.py --method trades --norm l2 --epsilon_train 1.5 --classes candle

# Train TRADES with L_inf norm (eps=8/255, 50 steps):
python -u training/train_adv_model.py --method trades --norm linf --epsilon_train 8.0 --classes candle

# Evaluate trained model across all 5 attacks (PGD Linf, APGD Linf, APGD L2, APGD L1, PGD L0):
python -u attacks/evaluate.py --model trades_l2 --classes candle --attack all
python -u attacks/evaluate.py --model trades --classes candle --attack all
```

### 2. Generate Final 3-Table Results CSV

Once evaluations finish, generate the standardized 3-table comparison report matching `results/results_visa_trades.csv`:

```bash
python custom_experiments/utils/generate_results_csv.py --model trades_l2 --dataset visa
# Generates results/results_visa_trades_l2.csv
```
