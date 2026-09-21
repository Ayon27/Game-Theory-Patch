#!/usr/bin/env python3
"""
CLI Entrypoint: Game-Theoretic Minimax Evaluation Framework
===========================================================
Usage:
    python run_game_framework.py --dataset visa --class_name all --samples 100 --eps 8 --defense_pool wrn dino
    python run_game_framework.py --dataset visa --class_name candle --samples 100 --eps 8
"""

import argparse
import sys
import numpy as np
import torch
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import os
from configs.default_config import add_common_cli_arguments, parse_and_merge_config, DEFAULT_CONFIG
from datasets.utils import get_dataloader
from models.model_wrapper import get_model
from game_theory.payoff_evaluator import run_game_theoretic_evaluation
from utils import resolve_target_classes, cleanup_gpu, print_banner, print_class_header


def main():
    parser = argparse.ArgumentParser(
        description="Run Game-Theoretic Minimax Ensembling & Adversarial Evaluation"
    )
    parser = add_common_cli_arguments(parser)
    parser.add_argument("--defense_pool", type=str, nargs="+", default=["wrn", "dino"],
                        help="List of defense models in candidate pool.")
    parser.add_argument("--aggregation", type=str, default="softmax_avg",
                        choices=["softmax_avg", "majority_vote"],
                        help="Ensemble aggregation strategy.")
    parser.add_argument("--game_n", type=int, default=2,
                        help="Maximum defense ensemble subset size.")

    args = parser.parse_args()
    config = parse_and_merge_config(args)

    device = config.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    dataset_name = config.get("dataset", "visa").lower()
    image_size = config.get("image_size", 224)
    mode = config.get("mode", "both")
    batch_size = config.get("batch_size", 16)
    samples = config.get("samples", -1)
    epsilon = config.get("epsilon_test", 8.0 / 255.0)
    steps = config.get("steps", 20)
    target_classes = resolve_target_classes(config, args.classes)

    print_banner("GAME-THEORETIC BATCH EVALUATION PLAN", {
        "Dataset": f"{dataset_name.upper()} | Target Classes ({len(target_classes)}): {target_classes}",
        "Defense Pool": f"{args.defense_pool} | Epsilon: {epsilon * 255:.1f}/255 | Steps: {steps}",
        "Aggregation": f"{args.aggregation} | Max Ensemble Size: {args.game_n}",
    })

    results_by_class = {}

    for idx, cls in enumerate(target_classes, start=1):
        print_class_header(idx, len(target_classes), f"EVALUATING CLASS: {cls}")

        try:
            _, test_loader = get_dataloader(
                dataset_name=dataset_name, class_name=cls,
                data_dir=config.get("data_dir", DEFAULT_CONFIG["data_dir"]), image_size=image_size,
                train_batch_size=batch_size, test_batch_size=batch_size,
                num_workers=config.get("num_workers", DEFAULT_CONFIG["num_workers"]),
                seed=config.get("seed", 42), max_samples=samples
            )

            defense_experts = {}
            ckpt_dir = config.get("checkpoint_dir", DEFAULT_CONFIG["checkpoint_dir"])
            training_type = config.get("training_type", DEFAULT_CONFIG["training_type"])
            for name in args.defense_pool:
                # Check for trained checkpoint across direct, typed, and legacy directories
                possible_paths = [
                    os.path.join(ckpt_dir, name, f"{dataset_name}_{cls}_wa.pth"),
                    os.path.join(ckpt_dir, name, f"{dataset_name}_{cls}_last.pth"),
                    os.path.join(ckpt_dir, training_type, name, f"{dataset_name}_{cls}_wa.pth"),
                    os.path.join(ckpt_dir, training_type, name, f"{dataset_name}_{cls}_last.pth"),
                ]
                ckpt_path = None
                for p in possible_paths:
                    if os.path.exists(p):
                        ckpt_path = p
                        break

                exp = get_model(
                    model_name=name, mode=mode,
                    training_type=training_type,
                    num_classes=config.get("num_classes", DEFAULT_CONFIG["num_classes"]),
                    image_size=image_size, device=device,
                    target_size=config.get("target_size", DEFAULT_CONFIG["target_size"]),
                    checkpoint_path=ckpt_path,
                    pretrained=config.get("pretrained", DEFAULT_CONFIG["pretrained"]),
                    pretrained_path=config.get("pretrained_path", None)
                )
                defense_experts[exp.model_name] = exp

            solution = run_game_theoretic_evaluation(
                defense_experts=defense_experts, test_loader=test_loader,
                epsilon=epsilon, steps=steps, game_n=args.game_n,
                mode=mode, aggregation=args.aggregation, device=device
            )
            results_by_class[cls] = solution

        except Exception as e:
            print(f"ERROR on class '{cls}': {e}")

        cleanup_gpu()

    if results_by_class:
        print("\n" + "=" * 75)
        print("SUMMARY ACROSS ALL EVALUATED CLASSES")
        print("=" * 75)
        print(f"{'Class':<20} | {'Guaranteed v*':<15} | {'Uniform v':<15} | {'Advantage':<12}")
        print("-" * 75)
        v_stars = []
        for cls, sol in results_by_class.items():
            v_s = sol["game_value"] * 100
            u_v = sol["uniform_value"] * 100
            adv = sol["game_advantage"] * 100
            v_stars.append(v_s)
            print(f"{cls:<20} | {v_s:6.2f}%         | {u_v:6.2f}%         | +{adv:5.2f}%")
        print("-" * 75)
        print(f"{'MEAN':<20} | {np.mean(v_stars):6.2f}%")
        print("=" * 75 + "\n")


if __name__ == "__main__":
    main()
