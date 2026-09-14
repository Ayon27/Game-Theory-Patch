#!/usr/bin/env python3
"""
CLI Entrypoint: Adversarial Training on VisA and MVTec (Auto-Integrated Diffusion)
===================================================================================
Automatically ensures diffusion auxiliary pools exist (trains diffusion model and
generates DDIM synthetic samples if missing) and executes TRADES + Weight Averaging.

Usage:
    # Train all 12 classes of VisA in one go (auto-generates diffusion pool if missing):
    python run_adv_training.py --model_name diffusion --dataset visa --class_name all --epochs 100 --batch_size 16 --eps 8

    # Train a custom subset of classes:
    python run_adv_training.py --model_name diffusion --dataset visa --classes candle capsules cashew --epochs 100

    # Train a single class:
    python run_adv_training.py --model_name diffusion --dataset visa --class_name candle --epochs 100
"""

import argparse
import sys
import torch
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.default_config import (
    add_common_cli_arguments,
    parse_and_merge_config,
    VISA_CLASSES,
    MVTEC_CLASSES,
)
from training.train_adversarial import run_adversarial_training


def main():
    parser = argparse.ArgumentParser(
        description="Run Adversarial Training for Custom Models (Diffusion / RAMP) on VisA and MVTec"
    )
    parser = add_common_cli_arguments(parser)
    args = parser.parse_args()

    config = parse_and_merge_config(args)
    dataset = config.get("dataset", "visa").lower()

    # Determine target classes list
    if args.classes:
        target_classes = args.classes
    elif str(config.get("class_name", "")).lower() == "all":
        target_classes = VISA_CLASSES if dataset == "visa" else MVTEC_CLASSES
    else:
        target_classes = [config.get("class_name", "candle")]

    print("\n" + "=" * 75)
    print(f"BATCH ADVERSARIAL TRAINING PLAN")
    print(f"Dataset: {dataset.upper()} | Model: {config.get('model_name', 'wrn').upper()} | Training Type: {config.get('training_type', 'diffusion').upper()}")
    print(f"Total Classes ({len(target_classes)}): {target_classes}")
    print(f"Epochs: {config.get('epochs', 100)} | Batch Size: {config.get('batch_size', 16)} | Eps: {config.get('epsilon', 8/255)*255:.1f}/255")
    print("=" * 75 + "\n")

    completed = []
    failed = []

    for idx, cls in enumerate(target_classes, start=1):
        print("\n" + "#" * 75)
        print(f"STARTING CLASS [{idx}/{len(target_classes)}]: {cls.upper()}")
        print("#" * 75)

        cls_config = config.copy()
        cls_config["class_name"] = cls

        try:
            ckpt_path = run_adversarial_training(cls_config)
            completed.append((cls, ckpt_path))
        except Exception as e:
            import traceback
            print(f"\n[ERROR] Training failed for class '{cls}': {e}")
            traceback.print_exc()
            failed.append((cls, str(e)))

        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("\n" + "=" * 75)
    print("BATCH TRAINING COMPLETED")
    print(f"Successfully trained ({len(completed)}/{len(target_classes)}): {[c[0] for c in completed]}")
    if failed:
        print(f"Failed classes ({len(failed)}): {failed}")
    print("=" * 75 + "\n")


if __name__ == "__main__":
    main()
