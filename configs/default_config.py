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
    "training_type": "diffusion",          # Adversarial training type: 'diffusion', 'ramp'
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
    "beta": 1.0,                           # TRADES trade-off parameter (tuned for anomaly detection)
    "tau": 0.995,                          # WA shadow model EMA decay (DM-Improves-AT)
    "ls": 0.0,                             # Label smoothing parameter (0.0 for crisp binary decision)
    "pos_weight": 25.0,                    # Positive class weight for spatial patch BCE (balances 98% background)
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
    "triage_mode": "both",                 # 'both', 'topk' (patch-pooled), or 'head' (linear classification head)

    # ─── Diffusion Generative Process & Synthetic Data Pipeline (DM-Improves-AT) ───
    "aux_data_dir": "data/diffusion_data", # Directory where auxiliary .npz files are saved
    "aux_data_filename": None,             # Explicit path to .npz pool (auto-resolved if None)
    "unsup_fraction": 0.0,                 # Ratio of aux diffusion samples per batch (0.0 = train on 100% real images)
    "auto_generate_diffusion": True,       # Automatically train diffusion & generate .npz pool if missing
    "force_diffusion_gen": False,          # Force regeneration of diffusion pool even if existing
    "diffusion_epochs": 50,                # Epochs to train generative diffusion U-Net
    "diffusion_lr": 1e-4,                  # Learning rate for diffusion U-Net
    "ddim_steps": 25,                      # DDIM fast deterministic sampling steps
    "aux_pool_size": 2000,                 # Number of synthetic samples to generate into .npz pool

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
    "defense_pool": ["diffusion", "dino"], # Models in defense candidate pool
    "top_k_patch": 3,                      # Top-k patches averaged for patch-to-image score
}


def add_common_cli_arguments(parser):
    """Adds standardized CLI arguments to an argparse.ArgumentParser."""
    D = DEFAULT_CONFIG
    # Data & Dataset
    parser.add_argument("--dataset", type=str, default=D["dataset"], choices=["visa", "mvtec"], help="Target dataset.")
    parser.add_argument("--class_name", type=str, default=D["class_name"], help="Target class name or 'all'.")
    parser.add_argument("--classes", type=str, nargs="+", default=None, help="Specific list of classes to process.")
    parser.add_argument("--data_dir", type=str, default=D["data_dir"], help="Root dataset directory.")
    parser.add_argument("--image_size", type=int, default=D["image_size"], help="Spatial image resolution.")
    parser.add_argument("--batch_size", type=int, default=D["train_batch_size"], help="Batch size.")
    parser.add_argument("--samples", type=int, default=D["samples"], help="Test samples (-1 for all).")
    parser.add_argument("--seed", type=int, default=D["seed"], help="Random seed.")

    # Diffusion & Aux Data
    parser.add_argument("--aux_data_filename", type=str, default=None, help="Path to pre-generated .npz file.")
    parser.add_argument("--aux_data_dir", type=str, default=D["aux_data_dir"], help="Auxiliary data directory.")
    parser.add_argument("--unsup_fraction", type=float, default=D["unsup_fraction"], help="Aux sample fraction (0.7).")
    parser.add_argument("--no_auto_diffusion", action="store_false", dest="auto_generate_diffusion", default=True, help="Disable auto diffusion.")
    parser.add_argument("--force_diffusion_gen", action="store_true", default=False, help="Force aux pool regeneration.")
    parser.add_argument("--diffusion_epochs", type=int, default=D["diffusion_epochs"], help="Diffusion training epochs.")
    parser.add_argument("--ddim_steps", type=int, default=D["ddim_steps"], help="DDIM sampling steps.")
    parser.add_argument("--aux_pool_size", type=int, default=D["aux_pool_size"], help="Synthetic pool size.")

    # Model & Mode
    parser.add_argument("--model_name", type=str, default=D["model_name"], help="Model architecture ('wrn', 'dino').")
    parser.add_argument("--training_type", type=str, default=D["training_type"], choices=["diffusion", "ramp"], help="Training type.")
    parser.add_argument("--mode", type=str, default=D["mode"], choices=["image", "patch", "both"], help="Output mode.")
    parser.add_argument("--target_size", type=int, default=D["target_size"], help="Optional target downsample size (e.g. 32). Default: None (native image_size).")
    parser.add_argument("--device", type=str, default=D["device"], choices=["cuda", "cpu"], help="Compute device.")

    # Training & Attack Hyperparameters
    parser.add_argument("--training_mode", type=str, default=D["training_mode"], choices=["trades", "pgd_at"], help="Training mode.")
    parser.add_argument("--beta", type=float, default=D["beta"], help="TRADES beta.")
    parser.add_argument("--tau", type=float, default=D["tau"], help="Weight Averaging decay tau.")
    parser.add_argument("--ls", type=float, default=D["ls"], help="Label smoothing factor.")
    parser.add_argument("--optimizer", type=str, default=D["optimizer"], choices=["sgd", "adamw"], help="Optimizer.")
    parser.add_argument("--clip_grad", type=float, default=D["clip_grad"], help="Gradient clipping max norm.")
    parser.add_argument("--eps", "--epsilon", type=float, default=8.0, dest="epsilon_int", help="Perturbation budget (8 for 8/255).")
    parser.add_argument("--steps", type=int, default=D["step_test"], help="Attack steps for evaluation.")
    parser.add_argument("--step_train", type=int, default=D["step_train"], help="Attack steps for training.")
    parser.add_argument("--epochs", type=int, default=D["epochs"], help="Total training epochs.")
    parser.add_argument("--lr", type=float, default=D["lr"], help="Learning rate.")
    parser.add_argument("--weight_decay", type=float, default=D["weight_decay"], help="Weight decay.")
    parser.add_argument("--checkpoint_dir", type=str, default=D["checkpoint_dir"], help="Checkpoint directory.")
    parser.add_argument("--save_checkpoint_interval", type=int, default=D.get("save_checkpoint_interval", 20), help="Checkpoint save interval.")
    parser.add_argument("--gradient_checkpointing", action="store_true", default=D["gradient_checkpointing"], help="Enable gradient checkpointing.")
    parser.add_argument("--eval_clean", action="store_true", default=D["eval_clean"], help="Run clean eval after training.")
    parser.add_argument("--no_eval_clean", action="store_false", dest="eval_clean", help="Disable clean eval.")
    parser.add_argument("--pos_weight", type=float, default=D.get("pos_weight", 25.0), help="Positive class weight for patch BCE.")
    parser.add_argument("--pretrained", action="store_true", default=D.get("pretrained", False), help="Use pretrained backbone weights.")
    parser.add_argument("--triage_mode", type=str, default=D.get("triage_mode", "both"), choices=["both", "topk", "head"], help="Triage evaluation mode.")
    parser.add_argument("--attack_type", type=str, default=D["attack_type"],
                        choices=["all", "pgd", "apgd_linf", "apgd_l2", "apgd_l1", "mim", "ae_saga"], help="Attack type.")
    return parser


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_and_merge_config(cli_args):
    """Merges parsed CLI arguments with default config dictionary."""
    config = DEFAULT_CONFIG.copy()
    for k, v in vars(cli_args).items():
        if v is not None:
            config[k] = v

    # Convert integer-based epsilon (e.g. 8) to normalized float (8/255)
    if "epsilon_int" in config:
        config["epsilon"] = config["epsilon_int"] / 255.0
        config["epsilon_test"] = config["epsilon_int"] / 255.0
        config["epsilon_train"] = config["epsilon_int"] / 255.0

    # Initialize seed globally
    set_seed(config.get("seed", 42))

    return config
