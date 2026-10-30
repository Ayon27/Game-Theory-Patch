#!/usr/bin/env python3
"""
CLI Entrypoint: Game-Theoretic Minimax Evaluation Framework
===========================================================
Usage:
    python run_game_framework.py --dataset visa --class_name all --samples 100 --eps 8 --defense_pool wrn dino
    python run_game_framework.py --dataset visa --class_name candle --samples 100 --eps 8
"""

import argparse
import json
import sys
import numpy as np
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
    parser.add_argument("--defense_runs", nargs="*", default=None,
                        help="Run name per expert, e.g. dino=dev_R2 wrn=wrn_trades (default <model>_trades).")
    parser.add_argument("--which", type=str, default="ema", choices=["last", "ema"])
    args = parser.parse_args()
    config = parse_and_merge_config(args)

    device = config.get("device", DEFAULT_CONFIG["device"])
    dataset_name = config.get("dataset", DEFAULT_CONFIG["dataset"]).lower()
    image_size = config.get("image_size", DEFAULT_CONFIG["image_size"])
    mode = config.get("mode", DEFAULT_CONFIG["mode"])
    test_batch_size = config.get("test_batch_size", DEFAULT_CONFIG["test_batch_size"])
    samples = config.get("samples", DEFAULT_CONFIG["samples"])
    epsilon_test = config.get("epsilon_test", DEFAULT_CONFIG["epsilon_test"])
    step_test = config.get("step_test", DEFAULT_CONFIG["step_test"])
    game_n = config.get("game_n", DEFAULT_CONFIG["game_n"])
    aggregation = config.get("aggregation", DEFAULT_CONFIG["aggregation"])
    defense_pool = config.get("defense_pool", DEFAULT_CONFIG["defense_pool"])
    target_classes = resolve_target_classes(config, args.classes)

    print_banner("GAME-THEORETIC BATCH EVALUATION PLAN", {
        "Dataset": f"{dataset_name.upper()} | Target Classes ({len(target_classes)}): {target_classes}",
        "Defense Pool": f"{defense_pool} | Epsilon: {epsilon_test * 255:.1f}/255 | Steps: {step_test}",
        "Aggregation": f"{aggregation} | Max Ensemble Size: {game_n}",
    })

    results_by_class = {}

    for idx, cls in enumerate(target_classes, start=1):
        print_class_header(idx, len(target_classes), f"EVALUATING CLASS: {cls}")

        try:
            _, test_loader = get_dataloader(
                dataset_name=dataset_name, class_name=cls,
                data_dir=config.get("data_dir", DEFAULT_CONFIG["data_dir"]), image_size=image_size,
                train_batch_size=test_batch_size, test_batch_size=test_batch_size,
                num_workers=config.get("num_workers", DEFAULT_CONFIG["num_workers"]),
                seed=config.get("seed", DEFAULT_CONFIG["seed"]), max_samples=samples
            )

            defense_experts = {}
            ckpt_dir = config.get("checkpoint_dir", DEFAULT_CONFIG["checkpoint_dir"])
            training_type = config.get("training_type", DEFAULT_CONFIG["training_type"])
            run_map = dict(item.split("=", 1) for item in (args.defense_runs or []))
            for name in defense_pool:
                # Finished run directories only (DONE marker); no silent fallback to stale *_wa.pth files.
                run = run_map.get(name, f"{name}_trades")
                run_dir = os.path.join(ckpt_dir, "runs", run, f"{dataset_name}_{cls}")
                ckpt_path = os.path.join(run_dir, f"{args.which}.pth")
                if not os.path.exists(os.path.join(run_dir, "DONE")) or not os.path.exists(ckpt_path):
                    raise FileNotFoundError(f"No finished checkpoint for '{name}' at {ckpt_path}")
                run_cfg_path = os.path.join(run_dir, "config.json")
                run_cfg = json.loads(Path(run_cfg_path).read_text()) if os.path.exists(run_cfg_path) else {}
                exp = get_model(
                    model_name=name, mode=mode,
                    training_type=training_type,
                    num_classes=config.get("num_classes", DEFAULT_CONFIG["num_classes"]),
                    image_size=image_size, device=device,
                    checkpoint_path=ckpt_path,
                    pretrained=config.get("pretrained", DEFAULT_CONFIG["pretrained"]),
                    pretrained_path=config.get("pretrained_path", DEFAULT_CONFIG["pretrained_path"]),
                    dino_hf_path=run_cfg.get("dino_hf_path", DEFAULT_CONFIG["dino_hf_path"]),
                )
                defense_experts[exp.model_name] = exp

            solution = run_game_theoretic_evaluation(
                defense_experts=defense_experts, test_loader=test_loader,
                epsilon=epsilon_test, steps=step_test, game_n=game_n,
                mode=mode, aggregation=aggregation, device=device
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
