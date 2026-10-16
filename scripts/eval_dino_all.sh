#!/usr/bin/env bash
# ==============================================================================
# Evaluate a finished run under both protocols: strong PGD-100 and PatchGuard PGD-1000.
# Usage: ./scripts/eval_dino_all.sh [DATASET] [WHICH]      env: RUN_NAME (dino_trades)
# ==============================================================================
set -eo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bash "${DIR}/eval_adv_dino_all.sh" 100 "${1:-visa}" "${2:-ema}" strong
ATTACKS=pgd RESTARTS=1 bash "${DIR}/eval_adv_dino_all.sh" 1000 "${1:-visa}" "${2:-ema}" pg
