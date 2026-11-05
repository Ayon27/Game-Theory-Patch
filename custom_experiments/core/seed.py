import os
import sys
# Enforce deterministic cuBLAS workspace config BEFORE PyTorch CUDA initialization
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import random
import numpy as np
import torch

# Ensure patchguard path is accessible
PATCHGUARD_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "patchguard"))
if PATCHGUARD_PATH not in sys.path:
    sys.path.insert(0, PATCHGUARD_PATH)




# -------------------------------------------------------------------------
# Reproducibility / Determinism Guard
# -------------------------------------------------------------------------
# This block enforces deterministic behavior for all PyTorch operations.
# It fixes all known sources of nondeterminism on GPU, including:
#   - random number generation (Python / NumPy / PyTorch)
#   - cuDNN kernel auto-tuning
#   - cuBLAS nondeterministic matmul
#   - TF32 (Ampere Tensor Core math)
#   - CPU thread scheduling effects
#
# DO NOT remove unless performance is prioritized over reproducibility.
seed = 0
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
np.random.seed(seed)
random.seed(seed)

try:
    torch.use_deterministic_algorithms(True, warn_only=True)
except TypeError:
    torch.use_deterministic_algorithms(True)

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

if hasattr(torch.backends, 'cuda') and hasattr(torch.backends.cuda, 'matmul'):
    torch.backends.cuda.matmul.allow_tf32 = False
if hasattr(torch.backends, 'cudnn'):
    torch.backends.cudnn.allow_tf32 = False

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
# -------------------------------------------------------------------------

