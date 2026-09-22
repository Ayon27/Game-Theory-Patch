"""
Centralized Configuration & CLI Argument Management
===================================================
Provides single-source-of-truth defaults for adversarial training,
adversarial attack evaluation, and game-theoretic minimax ensembling
on VisA and MVTec anomaly datasets. All parameters are dynamically
overridable from terminal CLI arguments.
"""

import os
import random
import numpy as np
import torch
from pathlib import Path

# Base Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"

# Standard dataset classes
MVTEC_CLASSES = [
    "bottle", "cable", "capsule", "carpet", "grid",
    "hazelnut", "leather", "metal_nut", "pill", "screw",
    "tile", "toothbrush", "transistor", "wood", "zipper"
]

VISA_CLASSES = [
    "candle", "capsules", "cashew", "chewinggum",
    "fryum", "macaroni1", "macaroni2", "pcb1",
    "pcb2", "pcb3", "pcb4", "pipe_fryum"
]

# Classes with subtle/tiny defects where high beta (5.0) causes representation collapse
SUBTLE_ANOMALY_BETA = {
    "visa": {
        "capsules": 1.5,
        "fryum": 2.0,
    }
}


def get_class_beta(dataset: str, class_name: str, beta: float = None) -> float:
    """Returns class-adaptive TRADES beta if beta is unspecified or at default (5.0)."""
    default_beta = DEFAULT_CONFIG["beta"]
    if beta is None or beta == default_beta:
        subtle_map = SUBTLE_ANOMALY_BETA.get(str(dataset).lower(), {})
        return subtle_map.get(str(class_name).lower(), default_beta)
    return beta

DEFAULT_CONFIG = {
    # ─── Dataset & Data Loading ───
    "dataset": "visa",                     # 'visa' or 'mvtec'
    "class_name": "candle",                # Specific class within dataset
    "data_dir": str(DEFAULT_DATA_DIR),      # Path to dataset root
    "image_size": 224,                     # Default spatial resolution (224x224)
    "train_batch_size": 16,                # Batch size for training
    "test_batch_size": 16,                 # Batch size for testing
    "num_workers": 8,                      # Dataloader worker subprocesses
    "samples": -1,                         # Max test samples (-1 for full test set)
    "seed": 42,                            # Global deterministic seed

    # ─── Model & Task Formulation ───
    "model_name": "wrn",                   # Architecture: 'wrn', 'cait', 'dino'
    "training_type": "standard",           # Adversarial training type: 'standard', 'ramp'
    "mode": "both",                        # 'image' (2-class logits), 'patch' (patch scores), or 'both'
    "num_classes": 2,                      # Binary anomaly classification: 0=normal, 1=anomaly
    "patch_size": 14,                      # Patch size (14x14 -> 16x16 = 256 patches at 224x224)
    "target_size": None,                   # Optional downsampling resolution (e.g. 32), None for native image_size
    "device": "cuda" if torch.cuda.is_available() else "cpu",

    # ─── Adversarial Training (DM-Improves-AT & PGD-AT) ───
    "training_mode": "trades",             # 'trades' (DM-Improves-AT) or 'pgd_at'
    "epochs": 300,                         # Training epochs
    "lr": 0.001,                           # Learning rate
    "optimizer": "sgd",                    # 'sgd' (DM-Improves-AT with Nesterov) or 'adamw'
    "weight_decay": 5e-4,                  # Optimizer weight decay (0 on BN/biases)
    "beta": 5.0,                           # TRADES trade-off parameter (DM-Improves-AT standard: 5.0)
    "tau": 0.995,                          # WA shadow model EMA decay (DM-Improves-AT)
    "ls": 0.1,                             # Label smoothing parameter (DM-Improves-AT standard: 0.1)
    "pos_weight": 3.0,                     # Positive class weight for spatial patch BCE (balanced for anomaly recall)
    "clip_grad": 1.0,                      # Gradient clipping max norm
    "adv_train": True,                     # Enable adversarial training (PGD-AT / TRADES)
    "step_train": 10,                      # PGD attack steps during training (DM-Improves-AT standard: 10)
    "epsilon_train": 8.0 / 255.0,          # Perturbation budget for training (8/255)
    "use_pseudo_anomaly": True,            # Generate synthetic pseudo-anomalies during training
    "use_amp": True if torch.cuda.is_available() else False, # Enable Native Mixed Precision (AMP)
    "amp_dtype": "bfloat16" if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else "float16",
    "gradient_checkpointing": False,       # Disable gradient checkpointing on modern high-VRAM GPUs (A100/V100/RTX4090)
    "save_checkpoint_interval": 20,        # Epoch interval for saving intermediate checkpoints
    "checkpoint_dir": str(CHECKPOINT_DIR), # Output path for saving trained models
    "eval_clean": True,                    # Automatically evaluate clean accuracy and AUROC post-training
    "pretrained": True,                   # Load pretrained weights (e.g. ImageNet for WRN or ViT for DINO)
    "pretrained_path": None,               # Optional explicit path to custom pretrained checkpoint file
    "triage_mode": "topk",                 # 'topk' (patch-pooled anomaly triage), 'head', or 'both'
    "skip_existing": False,                # Skip classes whose final checkpoint already exists

    # ─── Adversarial Evaluation & Attacks ───
    "attack_type": "all",                  # 'all', 'pgd', 'apgd_linf', 'apgd_l2', 'apgd_l1', 'mim', 'ae_saga'
    "step_test": 20,                       # Attack steps during evaluation
    "epsilon_test": 8.0 / 255.0,           # L_inf perturbation budget for evaluation (8/255)
    "step_size": 2.0 / 255.0,              # Step size per iteration
    "apgd_n_iter": 40,                     # APGD iteration budget
    "apgd_restarts": 1,                    # APGD random restarts
    "ae_saga_samples": 4,                  # EOT sample count for AE-SAGA

    # ─── Game-Theoretic Framework (GaME) ───
    "game_n": 2,                           # Max defense subset ensemble size
    "aggregation": "softmax_avg",          # 'softmax_avg', 'majority_vote', or 'topk_patch_avg'
    "defense_pool": ["wrn", "dino"],       # Models in defense candidate pool
    "top_k_patch": 3,                      # Top-k patches averaged for patch-to-image score
}


def add_common_cli_arguments(parser):
    """Adds standardized CLI arguments using DEFAULT_CONFIG as single source of truth."""
    import argparse
    D = DEFAULT_CONFIG

    # Dataset & Data Loading
    parser.add_argument("--dataset", type=str, default=D["dataset"], choices=["visa", "mvtec"], help="Target dataset.")
    parser.add_argument("--class_name", type=str, default=D["class_name"], help="Target class name or 'all'.")
    parser.add_argument("--classes", type=str, nargs="+", default=None, help="Specific list of classes to process.")
    parser.add_argument("--data_dir", type=str, default=D["data_dir"], help="Root dataset directory.")
    parser.add_argument("--image_size", type=int, default=D["image_size"], help="Spatial image resolution.")
    parser.add_argument("--train_batch_size", type=int, default=D["train_batch_size"], help="Training batch size.")
    parser.add_argument("--test_batch_size", type=int, default=D["test_batch_size"], help="Testing batch size.")
    parser.add_argument("--num_workers", type=int, default=D["num_workers"], help="DataLoader worker processes.")
    parser.add_argument("--samples", type=int, default=D["samples"], help="Test samples (-1 for all).")
    parser.add_argument("--seed", type=int, default=D["seed"], help="Random seed.")

    # Model & Task Formulation
    parser.add_argument("--model_name", type=str, default=D["model_name"], help="Model architecture ('wrn', 'dino').")
    parser.add_argument("--training_type", type=str, default=D["training_type"], choices=["standard", "ramp"], help="Training type.")
    parser.add_argument("--mode", type=str, default=D["mode"], choices=["image", "patch", "both"], help="Output mode.")
    parser.add_argument("--num_classes", type=int, default=D["num_classes"], help="Number of classes.")
    parser.add_argument("--patch_size", type=int, default=D["patch_size"], help="Patch size in pixels.")
    parser.add_argument("--target_size", type=int, default=D["target_size"], help="Optional target downsample size (e.g. 32).")
    parser.add_argument("--device", type=str, default=D["device"], choices=["cuda", "cpu"], help="Compute device.")

    # Adversarial Training (DM-Improves-AT & PGD-AT)
    parser.add_argument("--training_mode", type=str, default=D["training_mode"], choices=["trades", "pgd_at"], help="Training mode.")
    parser.add_argument("--epochs", type=int, default=D["epochs"], help="Total training epochs.")
    parser.add_argument("--lr", type=float, default=D["lr"], help="Learning rate.")
    parser.add_argument("--optimizer", type=str, default=D["optimizer"], choices=["sgd", "adamw"], help="Optimizer.")
    parser.add_argument("--weight_decay", type=float, default=D["weight_decay"], help="Weight decay.")
    parser.add_argument("--beta", type=float, default=D["beta"], help="TRADES beta trade-off parameter.")
    parser.add_argument("--tau", type=float, default=D["tau"], help="Weight Averaging decay tau.")
    parser.add_argument("--ls", type=float, default=D["ls"], help="Label smoothing factor.")
    parser.add_argument("--pos_weight", type=float, default=D["pos_weight"], help="Positive class weight for patch BCE.")
    parser.add_argument("--clip_grad", type=float, default=D["clip_grad"], help="Gradient clipping max norm.")
    parser.add_argument("--adv_train", action=argparse.BooleanOptionalAction, default=D["adv_train"], help="Enable/disable adversarial training.")
    parser.add_argument("--step_train", type=int, default=D["step_train"], help="Attack steps during training.")
    parser.add_argument("--epsilon_train", type=float, default=D["epsilon_train"], help="Perturbation budget for training.")
    parser.add_argument("--use_pseudo_anomaly", action=argparse.BooleanOptionalAction, default=D["use_pseudo_anomaly"], help="Generate pseudo-anomalies.")
    parser.add_argument("--use_amp", action=argparse.BooleanOptionalAction, default=D["use_amp"], help="Enable Native Mixed Precision (AMP).")
    parser.add_argument("--amp_dtype", type=str, default=D["amp_dtype"], help="AMP dtype (bfloat16 or float16).")
    parser.add_argument("--gradient_checkpointing", action=argparse.BooleanOptionalAction, default=D["gradient_checkpointing"], help="Enable/disable gradient checkpointing.")
    parser.add_argument("--save_checkpoint_interval", type=int, default=D["save_checkpoint_interval"], help="Checkpoint save interval.")
    parser.add_argument("--checkpoint_dir", type=str, default=D["checkpoint_dir"], help="Checkpoint directory.")
    parser.add_argument("--eval_clean", action=argparse.BooleanOptionalAction, default=D["eval_clean"], help="Run clean eval after training.")
    parser.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=D["pretrained"], help="Use pretrained backbone weights.")
    parser.add_argument("--pretrained_path", type=str, default=D["pretrained_path"], help="Path to custom pretrained checkpoint file.")
    parser.add_argument("--triage_mode", type=str, default=D["triage_mode"], choices=["both", "topk", "head"], help="Triage evaluation mode.")
    parser.add_argument("--skip_existing", action=argparse.BooleanOptionalAction, default=False, help="Skip training if checkpoint already exists.")

    # Adversarial Evaluation & Attacks
    parser.add_argument("--attack_type", type=str, default=D["attack_type"],
                        choices=["all", "pgd", "apgd_linf", "apgd_l2", "apgd_l1", "mim", "ae_saga"], help="Attack type.")
    parser.add_argument("--step_test", type=int, default=D["step_test"], help="Attack steps during evaluation.")
    parser.add_argument("--epsilon_test", type=float, default=D["epsilon_test"], help="Perturbation budget for evaluation.")
    parser.add_argument("--step_size", type=float, default=D["step_size"], help="Step size per attack iteration.")
    parser.add_argument("--apgd_n_iter", type=int, default=D["apgd_n_iter"], help="APGD iteration budget.")
    parser.add_argument("--apgd_restarts", type=int, default=D["apgd_restarts"], help="APGD random restarts.")
    parser.add_argument("--ae_saga_samples", type=int, default=D["ae_saga_samples"], help="EOT sample count for AE-SAGA.")

    # Game-Theoretic Framework (GaME)
    parser.add_argument("--game_n", type=int, default=D["game_n"], help="Max defense subset ensemble size.")
    parser.add_argument("--aggregation", type=str, default=D["aggregation"],
                        choices=["softmax_avg", "majority_vote", "topk_patch_avg"], help="Ensemble aggregation strategy.")
    parser.add_argument("--defense_pool", type=str, nargs="+", default=D["defense_pool"], help="Models in defense candidate pool.")
    parser.add_argument("--top_k_patch", type=int, default=D["top_k_patch"], help="Top-k patches averaged for patch-to-image score.")

    return parser


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        try:
            torch.set_float32_matmul_precision('high')
        except Exception:
            pass


def parse_and_merge_config(cli_args):
    """Merges parsed CLI arguments with default config dictionary. DEFAULT_CONFIG is the single source of truth."""
    config = DEFAULT_CONFIG.copy()
    for k, v in vars(cli_args).items():
        if v is not None and k in config:
            config[k] = v

    # Initialize seed globally and enable TF32 matmul precision
    set_seed(config.get("seed", 42))

    return config
