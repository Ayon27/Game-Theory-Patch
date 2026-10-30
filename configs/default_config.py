"""
Centralized Configuration & CLI Argument Management
===================================================
Provides single-source-of-truth defaults for adversarial training,
adversarial attack evaluation, and game-theoretic minimax ensembling
on VisA and MVTec anomaly datasets. All parameters are dynamically
overridable from terminal CLI arguments.
"""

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

# Per-class beta for subtle/tiny defects. WARNING: these values were chosen from TEST-SET
# results, so any run using --class_adaptive_beta leaks test information into training.
# Off by default; do not use it for reported numbers.
SUBTLE_ANOMALY_BETA = {
    "visa": {
        "capsules": 1.5,
        "fryum": 2.0,
        "macaroni1": 1.5,
        "macaroni2": 2.0,
        "pcb1": 1.5,
        "pcb4": 2.0,
    }
}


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
    "dino_hf_path": "vit_small_patch14_dinov2.lvd142m",  # timm DINOv2 backbone (register variants supported)
    "dino_freeze": "embed",                # 'none' (all trainable), 'embed' (patch+pos embed, if pretrained), 'backbone'
    "training_type": "standard",           # Adversarial training type: 'standard', 'ramp'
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
    "beta": 2.0,                           # TRADES trade-off parameter (DM-Improves-AT standard: 5.0)
    "ls": 0.1,                             # Label smoothing parameter (DM-Improves-AT standard: 0.1)
    "pos_weight": 3.0,                     # Positive class weight for spatial patch BCE (balanced for anomaly recall)
    "clip_grad": 1.0,                      # Gradient clipping max norm
    "adv_train": True,                     # Enable adversarial training (PGD-AT / TRADES)
    "step_train": 10,                      # PGD attack steps during training (DM-Improves-AT standard: 10)
    "epsilon_train": 8.0 / 255.0,          # Perturbation budget for training (8/255)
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
    "step_test": 20,                       # Attack steps during evaluation
    "epsilon_test": 8.0 / 255.0,           # L_inf perturbation budget for evaluation (8/255)
    "step_size": 2.0 / 255.0,              # Step size per iteration
    "apgd_n_iter": 40,                     # APGD iteration budget
    "apgd_restarts": 1,                    # APGD random restarts


    # ─── Game-Theoretic Framework (GaME) ───
    "game_n": 2,                           # Max defense subset ensemble size
    "aggregation": "softmax_avg",          # 'softmax_avg' or 'majority_vote'
    "defense_pool": ["wrn", "dino"],       # Models in defense candidate pool
    "top_k_patch": 5,                      # Top-k patches averaged for patch-to-image score (5 matches PatchGuard paper)
    "use_attention_reg": True,             # PatchGuard Attention Uniformity Regularization (ViT defense)
    "reg_alpha": 1.0,                      # Attention regularization loss weight (PatchGuard standard: 1.0)
    "reg_type": "kl_uniform",              # 'kl_uniform' (PatchGuard code, ~1e-4 in practice), 'kl_uniform_row' (per-row KL, N x larger),
                                           # 'relu_uniform' (old), 'inv_mass' (paper Eq. 4)
    "reg_on_adv": False,                   # Also regularize attention on the adversarial forward (PatchGuard does)

    # ─── Multi-task TRADES loss (training/losses.py) ───
    "inner_obj": "kl+threat",                     # Inner max: 'kl' (TRADES), 'threat' (detection+flip), 'kl+threat'
    "lambda_img": 0.25,                     # Weight of image-head KL in the robust term
    "lambda_patch": 1.0,                   # Weight of mean patch Bernoulli KL
    "lambda_score": 1.0,                   # Weight of Bernoulli KL on the top-k image score
    "img_clean_weight": 1.0,               # Weight of the clean image-head CE
    "detach_clean_target": False,          # TRADES / DM-AT do not detach the clean side of the KL (applies to trades and ramp)
    "class_adaptive_beta": False,          # Per-class beta table (TEST-SET tuned -> leakage; keep off for reported numbers)
    "inner_train_mode": False,             # Inner maximization in train mode (dropout on). False = eval mode, as in TRADES
    "rank_weight": 0.0,                    # Pairwise ranking loss on the ATTACKED detection score (0 = off); joint batch
    "rank_margin": 1.0,                    # Margin in logits: softplus(S_normal_adv - S_anomalous_adv + margin)
    "adv_bce_weight": 0.0,                 # Patch BCE on the attacked images with true masks (PatchGuard-style); 0 = off
    "ema": True,                           # Exponential weight averaging (DM-Improves-AT)
    "ema_decay": 0.995,
    "ema_warmup_frac": 0.025,
    "lr_min_factor": 0.0,                  # Cosine eta_min = lr * factor (PatchGuard: 0.0125); 0 -> 1e-6
    "run_name": None,                      # checkpoints/runs/<run_name>/<dataset>_<class>/
    "keep_epoch_ckpts": False,             # Also keep epoch_XXX.pth at every save interval
    "max_train_batches": 0,                # Debug: limit batches per epoch (0 = all)
    "anomaly_gen": "fgaware",              # 'fgaware' (PatchGuard-style) or 'legacy' (pre-fix generator)
    "patch_label_rule": "any",             # 'any' pixel (PatchGuard code) or 'frac' (>= 5% of patch, paper)
    "aux_data_path": None,                 # Optional generated normals (.npz or image folder)
    "aux_fraction": 0.0,                   # Fraction of each normal batch drawn from aux data
    "wrn_normalize": True,                 # ImageNet mean/std normalization inside pretrained WRN
    "wrn_trainable_from": "layer3",        # First trainable WRN stage ('layer1'..'layer4', 'all')

    # ─── Multi-norm RAMP loss (training/losses.py) ───
    "ramp_source_norm": "linf",            # RAMP source attack norm
    "ramp_target_norm": "l1",              # RAMP target attack norm
    "ramp_eps_source": 8.0 / 255.0,        # RAMP source epsilon budget (8/255)
    "ramp_eps_target": 255.0,              # RAMP target epsilon budget (255.0 on 224x224)
    "ramp_lbd": 1.5,                       # RAMP logit-pairing loss weight (lambda)
    "ramp_beta": 6.0,                      # RAMP robust loss weight; replaces --beta when training_mode=ramp
    "ramp_inner_obj": "ce",                # RAMP inner attack objective ('ce', 'threat', 'detection+flip')
    "ramp_attack": "pgd",                  # Attack method during training ('pgd' or 'apgd')
    "ramp_gp": False,                      # Enable Gradient Projection parameter merging (optional)
}


def get_class_beta(dataset: str, class_name: str, beta: float = None, adaptive: bool = False) -> float:
    """Returns beta; the per-class subtle-defect table only applies when adaptive=True."""
    base_beta = DEFAULT_CONFIG["beta"] if beta is None else beta
    if not adaptive:
        return base_beta
    subtle_map = SUBTLE_ANOMALY_BETA.get(str(dataset).lower(), {})
    subtle_val = subtle_map.get(str(class_name).lower())
    if subtle_val is not None:
        return min(base_beta, subtle_val)
    return base_beta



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
    parser.add_argument("--dino_hf_path", type=str, default=D["dino_hf_path"], help="timm DINOv2 backbone name.")
    parser.add_argument("--dino_freeze", type=str, default=D["dino_freeze"], choices=["none", "embed", "backbone"],
                        help="DINO backbone freezing: none | embed (patch+pos embed, if pretrained) | backbone.")
    parser.add_argument("--training_type", type=str, default=D["training_type"], choices=["standard", "ramp"], help="Training type.")
    parser.add_argument("--mode", type=str, default=D["mode"], choices=["image", "patch", "both"], help="Output mode.")
    parser.add_argument("--num_classes", type=int, default=D["num_classes"], help="Number of classes.")
    parser.add_argument("--patch_size", type=int, default=D["patch_size"], help="Patch size in pixels.")
    parser.add_argument("--device", type=str, default=D["device"], choices=["cuda", "cpu"], help="Compute device.")

    # Adversarial Training (DM-Improves-AT & PGD-AT & RAMP)
    parser.add_argument("--training_mode", type=str, default=D["training_mode"], choices=["trades", "pgd_at", "patchguard", "ramp"],
                        help="'trades' (ours), 'pgd_at', 'patchguard' (baseline recipe B2/B3), or 'ramp'.")
    parser.add_argument("--epochs", type=int, default=D["epochs"], help="Total training epochs.")
    parser.add_argument("--lr", type=float, default=D["lr"], help="Learning rate.")
    parser.add_argument("--optimizer", type=str, default=D["optimizer"], choices=["sgd", "adamw"], help="Optimizer.")
    parser.add_argument("--weight_decay", type=float, default=D["weight_decay"], help="Weight decay.")
    parser.add_argument("--beta", type=float, default=D["beta"], help="TRADES beta trade-off parameter.")
    parser.add_argument("--ls", type=float, default=D["ls"], help="Label smoothing factor.")
    parser.add_argument("--pos_weight", type=float, default=D["pos_weight"], help="Positive class weight for patch BCE.")
    parser.add_argument("--clip_grad", type=float, default=D["clip_grad"], help="Gradient clipping max norm.")
    parser.add_argument("--adv_train", action=argparse.BooleanOptionalAction, default=D["adv_train"], help="Enable/disable adversarial training.")
    parser.add_argument("--step_train", type=int, default=D["step_train"], help="Attack steps during training.")
    parser.add_argument("--epsilon_train", type=float, default=D["epsilon_train"], help="Perturbation budget for training.")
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
    parser.add_argument("--step_test", type=int, default=D["step_test"], help="Attack steps during evaluation.")
    parser.add_argument("--epsilon_test", type=float, default=D["epsilon_test"], help="Perturbation budget for evaluation.")
    parser.add_argument("--step_size", type=float, default=D["step_size"], help="Step size per attack iteration.")
    parser.add_argument("--apgd_n_iter", type=int, default=D["apgd_n_iter"], help="APGD iteration budget.")
    parser.add_argument("--apgd_restarts", type=int, default=D["apgd_restarts"], help="APGD random restarts.")


    # Game-Theoretic Framework (GaME)
    parser.add_argument("--game_n", type=int, default=D["game_n"], help="Max defense subset ensemble size.")
    parser.add_argument("--aggregation", type=str, default=D["aggregation"],
                        choices=["softmax_avg", "majority_vote"], help="Ensemble aggregation strategy.")
    parser.add_argument("--defense_pool", type=str, nargs="+", default=D["defense_pool"], help="Models in defense candidate pool.")
    parser.add_argument("--top_k_patch", type=int, default=D["top_k_patch"], help="Top-k patches averaged for patch-to-image score.")
    parser.add_argument("--use_attention_reg", action=argparse.BooleanOptionalAction, default=D["use_attention_reg"],
                        help="Enable PatchGuard attention uniformity regularization.")
    parser.add_argument("--reg_alpha", type=float, default=D["reg_alpha"], help="Attention regularization weight.")
    parser.add_argument("--reg_type", type=str, default=D["reg_type"],
                        choices=["kl_uniform", "kl_uniform_row", "relu_uniform", "inv_mass"])
    parser.add_argument("--reg_on_adv", action=argparse.BooleanOptionalAction, default=D["reg_on_adv"])

    # Multi-task TRADES loss
    parser.add_argument("--inner_obj", type=str, default=D["inner_obj"],
                        choices=["kl", "threat", "kl+threat", "detection", "kl+detection"],
                        help="Inner attack objective for TRADES")
    parser.add_argument("--lambda_img", type=float, default=D["lambda_img"])
    parser.add_argument("--lambda_patch", type=float, default=D["lambda_patch"])
    parser.add_argument("--lambda_score", type=float, default=D["lambda_score"])
    parser.add_argument("--img_clean_weight", type=float, default=D["img_clean_weight"])
    parser.add_argument("--detach_clean_target", action=argparse.BooleanOptionalAction, default=D["detach_clean_target"])
    parser.add_argument("--class_adaptive_beta", action=argparse.BooleanOptionalAction, default=D["class_adaptive_beta"],
                        help="Per-class beta table. It was tuned on TEST results: do not use for reported numbers.")
    parser.add_argument("--inner_train_mode", action=argparse.BooleanOptionalAction, default=D["inner_train_mode"],
                        help="Run the inner maximization in train mode (dropout active). Default: eval mode.")
    parser.add_argument("--rank_weight", type=float, default=D["rank_weight"],
                        help="Weight of the pairwise ranking loss on the attacked detection score (trades/ramp).")
    parser.add_argument("--rank_margin", type=float, default=D["rank_margin"], help="Ranking-loss margin in logits.")
    parser.add_argument("--adv_bce_weight", type=float, default=D["adv_bce_weight"],
                        help="Weight of the patch BCE on attacked images with true masks (trades/ramp).")
    parser.add_argument("--ema", action=argparse.BooleanOptionalAction, default=D["ema"])
    parser.add_argument("--ema_decay", type=float, default=D["ema_decay"])
    parser.add_argument("--ema_warmup_frac", type=float, default=D["ema_warmup_frac"])
    parser.add_argument("--lr_min_factor", type=float, default=D["lr_min_factor"])
    parser.add_argument("--run_name", type=str, default=D["run_name"])
    parser.add_argument("--keep_epoch_ckpts", action=argparse.BooleanOptionalAction, default=D["keep_epoch_ckpts"])
    parser.add_argument("--max_train_batches", type=int, default=D["max_train_batches"])
    parser.add_argument("--anomaly_gen", type=str, default=D["anomaly_gen"], choices=["fgaware", "legacy"])

    # RAMP Arguments
    parser.add_argument("--ramp_source_norm", type=str, default=D["ramp_source_norm"], help="RAMP source attack norm.")
    parser.add_argument("--ramp_target_norm", type=str, default=D["ramp_target_norm"], help="RAMP target attack norm.")
    parser.add_argument("--ramp_eps_source", type=float, default=D["ramp_eps_source"], help="RAMP source epsilon budget.")
    parser.add_argument("--ramp_eps_target", type=float, default=D["ramp_eps_target"], help="RAMP target epsilon budget.")
    parser.add_argument("--ramp_lbd", type=float, default=D["ramp_lbd"], help="RAMP logit pairing loss weight.")
    parser.add_argument("--ramp_beta", type=float, default=D["ramp_beta"],
                        help="RAMP robust loss weight (used instead of --beta when --training_mode ramp).")
    parser.add_argument("--ramp_inner_obj", type=str, default=D["ramp_inner_obj"], help="RAMP inner attack objective.")
    parser.add_argument("--ramp_attack", type=str, default=D["ramp_attack"], choices=["pgd", "apgd"], help="RAMP attack method.")
    parser.add_argument("--ramp_gp", action=argparse.BooleanOptionalAction, default=D["ramp_gp"], help="Enable RAMP Gradient Projection.")
    parser.add_argument("--patch_label_rule", type=str, default=D["patch_label_rule"], choices=["any", "frac"])
    parser.add_argument("--aux_data_path", type=str, default=D["aux_data_path"])
    parser.add_argument("--aux_fraction", type=float, default=D["aux_fraction"])
    parser.add_argument("--wrn_normalize", action=argparse.BooleanOptionalAction, default=D["wrn_normalize"])
    parser.add_argument("--wrn_trainable_from", type=str, default=D["wrn_trainable_from"],
                        choices=["layer1", "layer2", "layer3", "layer4", "all"])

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
