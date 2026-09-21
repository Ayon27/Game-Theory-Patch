#!/usr/bin/env python3
"""
Clean Evaluation CLI: Adversarially Trained Models on VisA & MVTec
==================================================================
Evaluates clean classification accuracy, normal/anomaly detection rates,
F1-score, Image AUROC, and Pixel AUROC for both standard (_last) and
Weight-Averaged (_wa) model checkpoints.

Usage:
    python run_eval_clean.py --dataset visa --class_name all --checkpoint_type both
    python run_eval_clean.py --dataset visa --class_name candle --checkpoint_type both
    python run_eval_clean.py --dataset visa --classes candle capsules cashew
"""

import os
import sys
import json
import time
import logging
import argparse
from pathlib import Path
from typing import Dict, Any

import torch
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.default_config import add_common_cli_arguments, parse_and_merge_config, DEFAULT_CONFIG
from datasets.utils import get_dataloader
from models.model_wrapper import get_model
from utils import resolve_target_classes, cleanup_gpu


def setup_logger(log_file=None):
    """Configures dual logging to console and persistent log file."""
    logger = logging.getLogger("clean_eval")
    logger.setLevel(logging.INFO)
    logger.handlers = []
    formatter = logging.Formatter(fmt="[%(asctime)s] [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    if log_file:
        os.makedirs(os.path.dirname(os.path.abspath(log_file)), exist_ok=True)
        file_handler = logging.FileHandler(log_file, mode="a", encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def format_markdown_report(results: Dict[str, Any], dataset: str, model_name: str, training_type: str) -> str:
    """Generates a GitHub-flavored Markdown evaluation report."""
    lines = [
        f"# Clean Evaluation Report: {model_name.upper()} ({training_type.upper()}) on {dataset.upper()}",
        "", f"**Generated:** {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}",
        f"**Total Classes Evaluated:** {len(results.get('classes', {}))}", "",
    ]

    has_both = results.get("has_both", False)
    lines.append("## Summary Table\n")

    if has_both:
        lines.append("| Class | WA Head Acc (%) | WA Top-K Acc (%) | Last Head Acc (%) | Delta Head | WA Img AUROC (%) | Last Img AUROC (%) | WA Pix AUROC (%) | Last Pix AUROC (%) |")
        lines.append("|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|")
        for cls, data in results.get("classes", {}).items():
            wa, last = data.get("wa", {}), data.get("last", {})
            delta = wa.get("accuracy", 0.0) - last.get("accuracy", 0.0)
            sign = "+" if delta > 0 else ""
            lines.append(
                f"| `{cls}` | **{wa.get('accuracy', 0.0):.2f}%** | **{wa.get('topk_accuracy', wa.get('accuracy', 0.0)):.2f}%** | "
                f"{last.get('accuracy', 0.0):.2f}% | {sign}{delta:.2f}% | "
                f"**{wa.get('image_auroc', 0.0):.2f}%** | {last.get('image_auroc', 0.0):.2f}% | "
                f"**{wa.get('pixel_auroc', 0.0):.2f}%** | {last.get('pixel_auroc', 0.0):.2f}% |"
            )
        mean_wa, mean_last = results.get("mean", {}).get("wa", {}), results.get("mean", {}).get("last", {})
        delta = mean_wa.get("accuracy", 0.0) - mean_last.get("accuracy", 0.0)
        sign = "+" if delta > 0 else ""
        lines.append(
            f"| **MEAN** | **{mean_wa.get('accuracy', 0.0):.2f}%** | **{mean_wa.get('topk_accuracy', mean_wa.get('accuracy', 0.0)):.2f}%** | "
            f"{mean_last.get('accuracy', 0.0):.2f}% | **{sign}{delta:.2f}%** | "
            f"**{mean_wa.get('image_auroc', 0.0):.2f}%** | {mean_last.get('image_auroc', 0.0):.2f}% | "
            f"**{mean_wa.get('pixel_auroc', 0.0):.2f}%** | {mean_last.get('pixel_auroc', 0.0):.2f}% |"
        )
    else:
        ck_type = results.get("checkpoint_type", "wa")
        lines.append("| Class | Head Acc (%) | Top-K Acc (%) | Normal Acc (%) | Anomaly Acc (%) | F1 (%) | Img AUROC (%) | Pix AUROC (%) |")
        lines.append("|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|")
        for cls, data in results.get("classes", {}).items():
            m = data.get(ck_type, {})
            lines.append(
                f"| `{cls}` | **{m.get('accuracy', 0.0):.2f}%** | **{m.get('topk_accuracy', m.get('accuracy', 0.0)):.2f}%** | "
                f"{m.get('normal_acc', 0.0):.2f}% | {m.get('anomaly_acc', 0.0):.2f}% | "
                f"{m.get('f1', 0.0):.2f}% | {m.get('image_auroc', 0.0):.2f}% | {m.get('pixel_auroc', 0.0):.2f}% |"
            )
        mean_m = results.get("mean", {}).get(ck_type, {})
        lines.append(
            f"| **MEAN** | **{mean_m.get('accuracy', 0.0):.2f}%** | **{mean_m.get('topk_accuracy', mean_m.get('accuracy', 0.0)):.2f}%** | "
            f"{mean_m.get('normal_acc', 0.0):.2f}% | {mean_m.get('anomaly_acc', 0.0):.2f}% | "
            f"{mean_m.get('f1', 0.0):.2f}% | {mean_m.get('image_auroc', 0.0):.2f}% | {mean_m.get('pixel_auroc', 0.0):.2f}% |"
        )

    return "\n".join(lines)


def run_evaluation(args):
    config = parse_and_merge_config(args)
    dataset_name = config.get("dataset", DEFAULT_CONFIG["dataset"]).lower()
    model_name = config.get("model_name", DEFAULT_CONFIG["model_name"]).lower()
    training_type = config.get("training_type", DEFAULT_CONFIG["training_type"]).lower()
    image_size = config.get("image_size", DEFAULT_CONFIG["image_size"])
    test_batch_size = config.get("test_batch_size", DEFAULT_CONFIG["test_batch_size"])
    device = config.get("device", DEFAULT_CONFIG["device"])
    checkpoint_dir = config.get("checkpoint_dir", DEFAULT_CONFIG["checkpoint_dir"])
    checkpoint_type = getattr(args, "checkpoint_type", "both").lower()
    top_k = config.get("top_k_patch", DEFAULT_CONFIG["top_k_patch"])
    patches_per_side = image_size // config.get("patch_size", DEFAULT_CONFIG["patch_size"])

    logger = setup_logger(getattr(args, "log_file", None))
    target_classes = resolve_target_classes(config, getattr(args, "classes", None))

    logger.info("=" * 78)
    logger.info("CLEAN MODEL EVALUATION BENCHMARK")
    logger.info(f"Dataset: {dataset_name.upper()} | Model: {model_name.upper()} ({training_type.upper()}) | Device: {device}")
    logger.info(f"Target Classes ({len(target_classes)}): {target_classes}")
    logger.info(f"Checkpoint Type: {checkpoint_type.upper()} | Batch Size: {test_batch_size} | Top-K: {top_k}")
    logger.info("=" * 78)

    save_dir = os.path.join(checkpoint_dir, training_type, model_name)
    eval_checkpoints = ["wa", "last"] if checkpoint_type == "both" else [checkpoint_type]

    results: Dict[str, Any] = {
        "dataset": dataset_name, "model_name": model_name,
        "training_type": training_type, "checkpoint_type": checkpoint_type,
        "has_both": checkpoint_type == "both", "classes": {}, "mean": {}
    }

    start_eval_time = time.time()

    for idx, cls in enumerate(target_classes, start=1):
        logger.info(f"\n[{idx}/{len(target_classes)}] Evaluating class: {cls.upper()}")
        results["classes"][cls] = {}

        try:
            _, test_loader = get_dataloader(
                dataset_name=dataset_name, class_name=cls,
                data_dir=config.get("data_dir", DEFAULT_CONFIG["data_dir"]), image_size=image_size,
                test_batch_size=test_batch_size, num_workers=config.get("num_workers", DEFAULT_CONFIG["num_workers"]),
                seed=config.get("seed", DEFAULT_CONFIG["seed"]), max_samples=config.get("samples", DEFAULT_CONFIG["samples"])
            )
            logger.info(f"  Test samples loaded: {len(test_loader.dataset)}")
        except Exception as e:
            logger.error(f"  Failed to load test dataset for '{cls}': {e}")
            continue

        for ck in eval_checkpoints:
            ckpt_path = os.path.join(save_dir, f"{dataset_name}_{cls}_{ck}.pth")
            if not os.path.exists(ckpt_path):
                alt1 = os.path.join(checkpoint_dir, model_name, f"{dataset_name}_{cls}_{ck}.pth")
                if os.path.exists(alt1):
                    ckpt_path = alt1
                else:
                    logger.warning(f"  Checkpoint not found: {ckpt_path}. Skipping '{ck}'.")
                    continue

            try:
                model = get_model(
                    model_name=model_name, training_type=training_type,
                    mode=config.get("mode", DEFAULT_CONFIG["mode"]),
                    num_classes=config.get("num_classes", DEFAULT_CONFIG["num_classes"]),
                    image_size=image_size,
                    device=device, checkpoint_path=ckpt_path,
                    target_size=config.get("target_size", DEFAULT_CONFIG["target_size"]),
                    pretrained=config.get("pretrained", DEFAULT_CONFIG["pretrained"]),
                    pretrained_path=config.get("pretrained_path", DEFAULT_CONFIG["pretrained_path"]),
                    triage_mode=config.get("triage_mode", DEFAULT_CONFIG["triage_mode"])
                )

                t0 = time.time()
                metrics = model.evaluate_dataloader(
                    test_loader, top_k=top_k, patches_per_side=patches_per_side
                )
                dur = time.time() - t0

                results["classes"][cls][ck] = metrics
                topk_str = f"TopK: {metrics.get('topk_accuracy', 0):6.2f}% | " if "topk_accuracy" in metrics else ""
                logger.info(
                    f"  [{ck.upper():4s}] Head: {metrics.get('accuracy', 0):6.2f}% | {topk_str}"
                    f"Normal: {metrics.get('normal_acc', 0):6.2f}% | "
                    f"Anom: {metrics.get('anomaly_acc', 0):6.2f}% | "
                    f"F1: {metrics.get('f1', 0):5.2f}% | "
                    f"Img AUC: {metrics.get('image_auroc', 0):6.2f}% | "
                    f"Pix AUC: {metrics.get('pixel_auroc', 0):6.2f}% ({dur:.2f}s)"
                )

                del model
                cleanup_gpu()

            except Exception as e:
                import traceback
                logger.error(f"  Error evaluating '{ck}' on '{cls}': {e}")
                logger.error(traceback.format_exc())

        if checkpoint_type == "both" and "wa" in results["classes"][cls] and "last" in results["classes"][cls]:
            delta = results["classes"][cls]["wa"]["accuracy"] - results["classes"][cls]["last"]["accuracy"]
            sign = "+" if delta > 0 else ""
            logger.info(f"  >> WA Advantage over Last: {sign}{delta:.2f}% Clean Accuracy")

    # Aggregate mean metrics
    logger.info("\n" + "=" * 78)
    logger.info("AGGREGATE BENCHMARK RESULTS")

    metric_keys = ["accuracy", "topk_accuracy", "normal_acc", "anomaly_acc", "f1", "image_auroc", "pixel_auroc"]

    for ck in eval_checkpoints:
        class_metrics = [results["classes"][c][ck] for c in results["classes"] if ck in results["classes"][c]]
        if not class_metrics:
            continue
        mean_metrics = {k: round(float(np.mean([m.get(k, 0) for m in class_metrics])), 2) for k in metric_keys}
        mean_metrics["count"] = len(class_metrics)
        results["mean"][ck] = mean_metrics

        logger.info(
            f"MEAN [{ck.upper():4s}] ({len(class_metrics)} classes): "
            f"Acc: {mean_metrics['accuracy']:6.2f}% | F1: {mean_metrics['f1']:5.2f}% | "
            f"Img AUROC: {mean_metrics['image_auroc']:6.2f}% | Pix AUROC: {mean_metrics['pixel_auroc']:6.2f}%"
        )

    total_eval_time = time.time() - start_eval_time
    logger.info(f"\nEvaluation finished in {total_eval_time:.1f}s ({total_eval_time / 60:.2f} mins).")

    if args.output_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        logger.info(f"Saved JSON results to: {args.output_json}")

    if args.output_md:
        os.makedirs(os.path.dirname(os.path.abspath(args.output_md)), exist_ok=True)
        md_content = format_markdown_report(results, dataset_name, model_name, training_type)
        with open(args.output_md, "w", encoding="utf-8") as f:
            f.write(md_content)
        logger.info(f"Saved Markdown report to: {args.output_md}")

    logger.info("=" * 78 + "\n")
    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate Clean Accuracy and AUROC for Trained Defense Models")
    parser = add_common_cli_arguments(parser)
    parser.add_argument("--checkpoint_type", type=str, default="both", choices=["wa", "last", "both"],
                        help="Checkpoint variant to evaluate.")
    parser.add_argument("--log_file", type=str, default="logs/eval_clean_wrn_visa.log")
    parser.add_argument("--output_json", type=str, default="results/clean_accuracy_wrn_visa.json")
    parser.add_argument("--output_md", type=str, default="results/clean_accuracy_wrn_visa.md")
    args = parser.parse_args()
    run_evaluation(args)


if __name__ == "__main__":
    main()
