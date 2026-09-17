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
    "device": "cuda" if torch.cuda.is_available() else "cpu",

    # ─── Adversarial Training (DM-Improves-AT & PGD-AT) ───
    "training_mode": "trades",             # 'trades' (DM-Improves-AT) or 'pgd_at'
    "epochs": 300,                         # Training epochs
    "lr": 0.001,                           # Learning rate
    "optimizer": "sgd",                    # 'sgd' (DM-Improves-AT with Nesterov) or 'adamw'
    "weight_decay": 5e-4,                  # Optimizer weight decay (0 on BN/biases)
    "beta": 5.0,                           # TRADES trade-off parameter (beta=5.0 from paper)
    "tau": 0.995,                          # WA shadow model EMA decay (DM-Improves-AT)
    "ls": 0.1,                             # Label smoothing parameter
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

    # ─── Diffusion Generative Process & Synthetic Data Pipeline (DM-Improves-AT) ───
    "aux_data_dir": "data/diffusion_data", # Directory where auxiliary .npz files are saved
    "aux_data_filename": None,             # Explicit path to .npz pool (auto-resolved if None)
    "unsup_fraction": 0.7,                 # Ratio of aux diffusion samples per batch (paper: 0.7)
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
    """Adds standardized CLI arguments to any argparse.ArgumentParser."""
    # Data & Dataset
    parser.add_argument("--dataset", type=str, default=DEFAULT_CONFIG["dataset"],
                        choices=["visa", "mvtec"], help="Target anomaly dataset.")
    parser.add_argument("--class_name", type=str, default=DEFAULT_CONFIG["class_name"],
                        help="Target object/class name (or 'all' to run all classes).")
    parser.add_argument("--classes", type=str, nargs="+", default=None,
                        help="Specific list of classes to process (e.g. --classes candle capsules).")
    parser.add_argument("--data_dir", type=str, default=DEFAULT_CONFIG["data_dir"],
                        help="Root directory where datasets are stored.")
    parser.add_argument("--image_size", type=int, default=DEFAULT_CONFIG["image_size"],
                        help="Spatial image resolution (e.g. 224).")
    parser.add_argument("--batch_size", type=int, default=DEFAULT_CONFIG["train_batch_size"],
                        help="Batch size for training and evaluation.")
    parser.add_argument("--samples", type=int, default=DEFAULT_CONFIG["samples"],
                        help="Number of test samples to evaluate (-1 for all).")
    parser.add_argument("--seed", type=int, default=DEFAULT_CONFIG["seed"],
                        help="Random seed for reproducibility.")

    # Diffusion Generative Process & Auxiliary Data Stream
    parser.add_argument("--aux_data_filename", type=str, default=None,
                        help="Path to pre-generated diffusion .npz file (e.g. data/diffusion_data/visa_candle_aux.npz).")
    parser.add_argument("--aux_data_dir", type=str, default=DEFAULT_CONFIG["aux_data_dir"],
                        help="Directory to check for pre-generated auxiliary diffusion pools.")
    parser.add_argument("--unsup_fraction", type=float, default=DEFAULT_CONFIG["unsup_fraction"],
                        help="Fraction of auxiliary diffusion samples in each training mini-batch (default: 0.7).")
    parser.add_argument("--no_auto_diffusion", action="store_false", dest="auto_generate_diffusion", default=True,
                        help="Disable automatic diffusion generation when aux data is missing.")
    parser.add_argument("--force_diffusion_gen", action="store_true", default=False,
                        help="Force regeneration of diffusion auxiliary pool even if .npz file exists.")
    parser.add_argument("--diffusion_epochs", type=int, default=DEFAULT_CONFIG["diffusion_epochs"],
                        help="Epochs to train generative diffusion U-Net if auto-generating (default: 50).")
    parser.add_argument("--ddim_steps", type=int, default=DEFAULT_CONFIG["ddim_steps"],
                        help="Accelerated deterministic DDIM sampling steps (default: 25).")
    parser.add_argument("--aux_pool_size", type=int, default=DEFAULT_CONFIG["aux_pool_size"],
                        help="Number of synthetic samples to generate into .npz pool (default: 2000).")

    # Model & Mode
    parser.add_argument("--model_name", type=str, default=DEFAULT_CONFIG["model_name"],
                        help="Target model architecture (e.g. 'wrn', 'cait', 'dino').")
    parser.add_argument("--training_type", type=str, default=DEFAULT_CONFIG["training_type"],
                        choices=["diffusion", "ramp"], help="Adversarial training type ('diffusion' or 'ramp').")
    parser.add_argument("--mode", type=str, default=DEFAULT_CONFIG["mode"],
                        choices=["image", "patch", "both"],
                        help="Output formulation: 'image' (logits), 'patch' (spatial scores), 'both'.")
    parser.add_argument("--device", type=str, default=DEFAULT_CONFIG["device"],
                        choices=["cuda", "cpu"], help="Compute device.")

    # Adversarial Training Hyperparameters (DM-Improves-AT & PGD-AT)
    parser.add_argument("--training_mode", type=str, default=DEFAULT_CONFIG["training_mode"],
                        choices=["trades", "pgd_at"],
                        help="Training method: 'trades' (DM-Improves-AT TRADES + WA) or 'pgd_at'.")
    parser.add_argument("--beta", type=float, default=DEFAULT_CONFIG["beta"],
                        help="TRADES regularization trade-off parameter beta (default: 5.0).")
    parser.add_argument("--tau", type=float, default=DEFAULT_CONFIG["tau"],
                        help="Weight Averaging (WA) exponential moving average decay tau (default: 0.995).")
    parser.add_argument("--ls", type=float, default=DEFAULT_CONFIG["ls"],
                        help="Label smoothing factor (default: 0.1).")
    parser.add_argument("--optimizer", type=str, default=DEFAULT_CONFIG["optimizer"],
                        choices=["sgd", "adamw"], help="Optimizer type ('sgd' or 'adamw').")
    parser.add_argument("--clip_grad", type=float, default=DEFAULT_CONFIG["clip_grad"],
                        help="Gradient clipping max norm (default: 1.0).")
    parser.add_argument("--eps", "--epsilon", type=float, default=8.0,
                        dest="epsilon_int", help="Perturbation budget in 0-255 range (default: 8 for 8/255).")
    parser.add_argument("--steps", type=int, default=DEFAULT_CONFIG["step_test"],
                        help="Number of attack steps for testing / evaluation.")
    parser.add_argument("--step_train", type=int, default=DEFAULT_CONFIG["step_train"],
                        help="Number of attack steps for adversarial training.")
    parser.add_argument("--epochs", type=int, default=DEFAULT_CONFIG["epochs"],
                        help="Total training epochs.")
    parser.add_argument("--lr", type=float, default=DEFAULT_CONFIG["lr"],
                        help="Learning rate.")
    parser.add_argument("--weight_decay", type=float, default=DEFAULT_CONFIG["weight_decay"],
                        help="Weight decay.")
    parser.add_argument("--checkpoint_dir", type=str, default=DEFAULT_CONFIG["checkpoint_dir"],
                        help="Directory for saving or loading checkpoints.")
    parser.add_argument("--no_adv_train", action="store_false", dest="adv_train", default=True,
                        help="Disable adversarial training (train clean model only).")
    parser.add_argument("--gradient_checkpointing", action="store_true",
                        default=DEFAULT_CONFIG["gradient_checkpointing"],
                        help="Enable gradient checkpointing to save VRAM on low-memory GPUs.")
    parser.add_argument("--eval_clean", action="store_true", default=DEFAULT_CONFIG["eval_clean"],
                        help="Automatically run clean evaluation benchmark after adversarial training.")
    parser.add_argument("--no_eval_clean", action="store_false", dest="eval_clean",
                        help="Disable automated clean evaluation after training.")
    parser.add_argument("--attack_type", type=str, default=DEFAULT_CONFIG["attack_type"],
                        choices=["all", "pgd", "apgd_linf", "apgd_l2", "apgd_l1", "mim", "ae_saga"],
                        help="Specific attack type to evaluate.")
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
