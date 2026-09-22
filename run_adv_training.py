#!/usr/bin/env python3
"""
CLI Entrypoint: Adversarial Training on VisA and MVTec
======================================================
Executes multi-task TRADES adversarial training + Weight Averaging.

Usage:
    python run_adv_training.py --model_name wrn --dataset visa --class_name all --epochs 300 --batch_size 16 --eps 8
    python run_adv_training.py --model_name dino --dataset visa --class_name candle --epochs 300
"""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.default_config import add_common_cli_arguments, parse_and_merge_config, DEFAULT_CONFIG
from training.train_adversarial import run_adversarial_training
from utils import resolve_target_classes, cleanup_gpu, print_banner, print_class_header


def main():
    parser = argparse.ArgumentParser(
        description="Run Adversarial Training (WRN / DINO) on VisA and MVTec"
    )
    parser = add_common_cli_arguments(parser)
    args = parser.parse_args()
    config = parse_and_merge_config(args)

    target_classes = resolve_target_classes(config, args.classes)
    dataset = config.get("dataset", DEFAULT_CONFIG["dataset"]).lower()

    print_banner("BATCH ADVERSARIAL TRAINING PLAN", {
        "Dataset": f"{dataset.upper()} | Model: {config.get('model_name', DEFAULT_CONFIG['model_name']).upper()}",
        f"Total Classes ({len(target_classes)})": target_classes,
        "Params": f"Epochs: {config.get('epochs', DEFAULT_CONFIG['epochs'])} | Batch Size: {config.get('train_batch_size', DEFAULT_CONFIG['train_batch_size'])} | Eps: {config.get('epsilon_train', DEFAULT_CONFIG['epsilon_train'])*255:.1f}/255",
    })

    completed, failed = [], []

    for idx, cls in enumerate(target_classes, start=1):
        print_class_header(idx, len(target_classes), f"STARTING CLASS: {cls}")

        cls_config = config.copy()
        cls_config["class_name"] = cls

        ckpt_dir = Path(config.get("checkpoint_dir", DEFAULT_CONFIG["checkpoint_dir"])) / config.get("model_name", DEFAULT_CONFIG["model_name"])
        expected_ckpt = ckpt_dir / f"{dataset}_{cls}_last.pth"
        if config.get("skip_existing", False) and expected_ckpt.exists():
            print(f"[SKIP] Checkpoint already exists for class '{cls}' at {expected_ckpt}. Skipping training.")
            completed.append((cls, str(expected_ckpt)))
            continue

        try:
            ckpt_path = run_adversarial_training(cls_config)
            completed.append((cls, ckpt_path))
        except Exception as e:
            import traceback
            print(f"\n[ERROR] Training failed for class '{cls}': {e}")
            traceback.print_exc()
            failed.append((cls, str(e)))

        cleanup_gpu()

    print_banner("BATCH TRAINING COMPLETED", {
        f"Successfully trained ({len(completed)}/{len(target_classes)})": [c[0] for c in completed],
        **({"Failed classes": failed} if failed else {}),
    })


if __name__ == "__main__":
    main()
