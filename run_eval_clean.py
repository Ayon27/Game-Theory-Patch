#!/usr/bin/env python3
"""
Clean Evaluation CLI: Adversarially Trained WRN Models on VisA & MVTec
======================================================================
Evaluates clean classification accuracy, normal/anomaly detection rates,
F1-score, Image AUROC, and Pixel AUROC for both standard (_last) and
Weight-Averaged (_wa) model checkpoints.

Usage:
    # Evaluate all 12 classes of VisA on GPU with detailed logging:
    python run_eval_clean.py --dataset visa --class_name all --checkpoint_type both

    # Evaluate a single class:
    python run_eval_clean.py --dataset visa --class_name candle --checkpoint_type both

    # Evaluate specific subset of classes:
    python run_eval_clean.py --dataset visa --classes candle capsules cashew
"""

import os
import sys
import json
import time
import logging
import argparse
from pathlib import Path
from typing import Dict, List, Any, Optional

import torch
import torch.nn.functional as F
import numpy as np

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.default_config import (
    VISA_CLASSES,
    MVTEC_CLASSES,
    add_common_cli_arguments,
    parse_and_merge_config,
)
from datasets.utils import get_dataloader, get_auc
from models.model_wrapper import get_model


def setup_logger(log_file: Optional[str] = None):
    """Configures dual logging to console and persistent log file."""
    logger = logging.getLogger("clean_eval")
    logger.setLevel(logging.INFO)
    logger.handlers = []

    formatter = logging.Formatter(
        fmt="[%(asctime)s] [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    if log_file:
        os.makedirs(os.path.dirname(os.path.abspath(log_file)), exist_ok=True)
        file_handler = logging.FileHandler(log_file, mode="a", encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


@torch.no_grad()
def evaluate_clean_model(model,
                         data_loader,
                         device: str = "cuda",
                         top_k: int = 3,
                         patches_per_side: int = 16) -> Dict[str, Any]:
    """
    Runs comprehensive clean inference on a DataLoader.
    Computes:
      - Overall Classification Accuracy (%)
      - Normal sample Accuracy / Specificity (%)
      - Anomaly detection Accuracy / Sensitivity / Recall (%)
      - Precision & F1 Score
      - Image-level AUROC (%)
      - Pixel-level AUROC (%)
    """
    model.eval()
    total_samples = 0
    correct_samples = 0

    tp = 0  # Anomalies correctly predicted as anomaly
    fp = 0  # Normal predicted as anomaly
    tn = 0  # Normal correctly predicted as normal
    fn = 0  # Anomalies predicted as normal

    test_scores = []
    test_labels = []
    test_masks = []

    for batch in data_loader:
        images = batch[0].to(device)
        labels = batch[1].to(device)
        masks = batch[2].to(device)
        bs = images.size(0)

        # Model forward pass
        out = model(images)
        if isinstance(out, tuple):
            logits, patch_scores = out
        else:
            if getattr(model, "mode", "image") == "image":
                logits = out
                patch_scores = None
            else:
                logits = None
                patch_scores = out

        # Classification metrics
        if logits is not None:
            preds = logits.argmax(dim=-1)
            correct_samples += (preds == labels).sum().item()
            total_samples += bs

            for p, y in zip(preds.view(-1), labels.view(-1)):
                p_item = int(p.item())
                y_item = int(y.item())
                if y_item == 1 and p_item == 1:
                    tp += 1
                elif y_item == 0 and p_item == 1:
                    fp += 1
                elif y_item == 0 and p_item == 0:
                    tn += 1
                elif y_item == 1 and p_item == 0:
                    fn += 1

        if patch_scores is not None:
            test_scores.append(patch_scores.cpu())
            test_labels.append(labels.cpu())
            test_masks.append(masks.cpu())

    acc = (correct_samples / total_samples) * 100.0 if total_samples > 0 else 0.0
    normal_total = tn + fp
    anomaly_total = tp + fn

    normal_acc = (tn / normal_total) * 100.0 if normal_total > 0 else 0.0
    anomaly_acc = (tp / anomaly_total) * 100.0 if anomaly_total > 0 else 0.0

    precision = (tp / (tp + fp)) * 100.0 if (tp + fp) > 0 else 0.0
    recall = (tp / (tp + fn)) * 100.0 if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    # AUROC metrics
    img_auroc = 0.0
    pix_auroc = 0.0
    if len(test_scores) > 0:
        raw_img_auc, raw_pix_auc = get_auc(
            test_scores, test_labels, test_masks,
            patches_per_side=patches_per_side,
            top_k=top_k
        )
        img_auroc = raw_img_auc * 100.0
        pix_auroc = raw_pix_auc * 100.0

    return {
        "accuracy": float(round(acc, 2)),
        "normal_acc": float(round(normal_acc, 2)),
        "anomaly_acc": float(round(anomaly_acc, 2)),
        "precision": float(round(precision, 2)),
        "recall": float(round(recall, 2)),
        "f1": float(round(f1, 2)),
        "image_auroc": float(round(img_auroc, 2)),
        "pixel_auroc": float(round(pix_auroc, 2)),
        "total_samples": total_samples,
        "confusion_matrix": {
            "tp": tp, "fp": fp, "tn": tn, "fn": fn
        }
    }


def format_markdown_report(results: Dict[str, Any],
                           dataset: str,
                           model_name: str,
                           training_type: str) -> str:
    """Generates a comprehensive GitHub-flavored Markdown evaluation report."""
    lines = []
    lines.append(f"# Clean Evaluation Report: {model_name.upper()} ({training_type.upper()}) on {dataset.upper()}")
    lines.append("")
    lines.append(f"**Generated:** {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}")
    lines.append(f"**Total Classes Evaluated:** {len(results.get('classes', {}))}")
    lines.append("")

    # Summary table
    has_both = results.get("has_both", False)
    lines.append("## Summary Table")
    lines.append("")

    if has_both:
        lines.append("| Class | WA Accuracy (%) | Last Accuracy (%) | Delta Acc | WA Img AUROC (%) | Last Img AUROC (%) | WA Pix AUROC (%) | Last Pix AUROC (%) |")
        lines.append("|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|")
        for cls, data in results.get("classes", {}).items():
            wa = data.get("wa", {})
            last = data.get("last", {})
            delta_acc = wa.get("accuracy", 0.0) - last.get("accuracy", 0.0)
            sign = "+" if delta_acc > 0 else ""
            lines.append(
                f"| `{cls}` | **{wa.get('accuracy', 0.0):.2f}%** | {last.get('accuracy', 0.0):.2f}% | {sign}{delta_acc:.2f}% | "
                f"**{wa.get('image_auroc', 0.0):.2f}%** | {last.get('image_auroc', 0.0):.2f}% | "
                f"**{wa.get('pixel_auroc', 0.0):.2f}%** | {last.get('pixel_auroc', 0.0):.2f}% |"
            )

        mean_wa = results.get("mean", {}).get("wa", {})
        mean_last = results.get("mean", {}).get("last", {})
        mean_delta = mean_wa.get("accuracy", 0.0) - mean_last.get("accuracy", 0.0)
        mean_sign = "+" if mean_delta > 0 else ""
        lines.append(
            f"| **MEAN (Overall)** | **{mean_wa.get('accuracy', 0.0):.2f}%** | {mean_last.get('accuracy', 0.0):.2f}% | **{mean_sign}{mean_delta:.2f}%** | "
            f"**{mean_wa.get('image_auroc', 0.0):.2f}%** | {mean_last.get('image_auroc', 0.0):.2f}% | "
            f"**{mean_wa.get('pixel_auroc', 0.0):.2f}%** | {mean_last.get('pixel_auroc', 0.0):.2f}% |"
        )
    else:
        ck_type = results.get("checkpoint_type", "wa")
        lines.append(f"| Class | Accuracy (%) | Normal Acc / Spec (%) | Anomaly Acc / Sens (%) | F1 Score (%) | Img AUROC (%) | Pix AUROC (%) |")
        lines.append("|:---|:---:|:---:|:---:|:---:|:---:|:---:|")
        for cls, data in results.get("classes", {}).items():
            m = data.get(ck_type, {})
            lines.append(
                f"| `{cls}` | **{m.get('accuracy', 0.0):.2f}%** | {m.get('normal_acc', 0.0):.2f}% | {m.get('anomaly_acc', 0.0):.2f}% | "
                f"{m.get('f1', 0.0):.2f}% | {m.get('image_auroc', 0.0):.2f}% | {m.get('pixel_auroc', 0.0):.2f}% |"
            )
        mean_m = results.get("mean", {}).get(ck_type, {})
        lines.append(
            f"| **MEAN (Overall)** | **{mean_m.get('accuracy', 0.0):.2f}%** | {mean_m.get('normal_acc', 0.0):.2f}% | {mean_m.get('anomaly_acc', 0.0):.2f}% | "
            f"{mean_m.get('f1', 0.0):.2f}% | {mean_m.get('image_auroc', 0.0):.2f}% | {mean_m.get('pixel_auroc', 0.0):.2f}% |"
        )

    lines.append("")
    lines.append("## Detailed Breakdown")
    lines.append("")
    for cls, data in results.get("classes", {}).items():
        lines.append(f"### Class: `{cls}`")
        for ck_name in (["wa", "last"] if has_both else [results.get("checkpoint_type", "wa")]):
            m = data.get(ck_name, {})
            cm = m.get("confusion_matrix", {})
            lines.append(f"- **Checkpoint `{ck_name.upper()}`**:")
            lines.append(f"  - Accuracy: `{m.get('accuracy', 0.0):.2f}%` ({m.get('total_samples', 0)} test samples)")
            lines.append(f"  - Normal Accuracy (Specificity): `{m.get('normal_acc', 0.0):.2f}%`")
            lines.append(f"  - Anomaly Accuracy (Sensitivity): `{m.get('anomaly_acc', 0.0):.2f}%`")
            lines.append(f"  - F1 Score: `{m.get('f1', 0.0):.2f}%` (Precision: `{m.get('precision', 0.0):.2f}%`, Recall: `{m.get('recall', 0.0):.2f}%`)")
            lines.append(f"  - Image AUROC: `{m.get('image_auroc', 0.0):.2f}%` | Pixel AUROC: `{m.get('pixel_auroc', 0.0):.2f}%`")
            lines.append(f"  - Confusion Matrix: TP={cm.get('tp', 0)}, FP={cm.get('fp', 0)}, TN={cm.get('tn', 0)}, FN={cm.get('fn', 0)}")
        lines.append("")

    return "\n".join(lines)


def run_evaluation(args):
    config = parse_and_merge_config(args)
    dataset_name = config.get("dataset", "visa").lower()
    model_name = config.get("model_name", "wrn").lower()
    training_type = config.get("training_type", "diffusion").lower()
    image_size = config.get("image_size", 224)
    batch_size = args.batch_size
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_dir = config.get("checkpoint_dir", "./checkpoints")
    checkpoint_type = args.checkpoint_type.lower()
    top_k = config.get("top_k_patch", 3)
    patches_per_side = image_size // config.get("patch_size", 14)

    logger = setup_logger(args.log_file)

    # Determine target classes
    if args.classes:
        target_classes = args.classes
    elif str(config.get("class_name", "")).lower() == "all":
        target_classes = VISA_CLASSES if dataset_name == "visa" else MVTEC_CLASSES
    else:
        target_classes = [config.get("class_name", "candle")]

    logger.info("=" * 78)
    logger.info("CLEAN MODEL EVALUATION BENCHMARK")
    logger.info(f"Dataset: {dataset_name.upper()} | Model: {model_name.upper()} ({training_type.upper()}) | Device: {device}")
    logger.info(f"Target Classes ({len(target_classes)}): {target_classes}")
    logger.info(f"Checkpoint Type: {checkpoint_type.upper()} | Batch Size: {batch_size} | Top-K: {top_k}")
    if torch.cuda.is_available() and "cuda" in device:
        logger.info(f"Active GPU: {torch.cuda.get_device_name(0)}")
    logger.info("=" * 78)

    save_dir = os.path.join(checkpoint_dir, training_type, model_name)
    eval_checkpoints = ["wa", "last"] if checkpoint_type == "both" else [checkpoint_type]

    results: Dict[str, Any] = {
        "dataset": dataset_name,
        "model_name": model_name,
        "training_type": training_type,
        "checkpoint_type": checkpoint_type,
        "has_both": checkpoint_type == "both",
        "classes": {},
        "mean": {}
    }

    start_eval_time = time.time()

    for idx, cls in enumerate(target_classes, start=1):
        logger.info(f"\n[{idx}/{len(target_classes)}] Evaluating class: {cls.upper()}")
        results["classes"][cls] = {}

        # 1. Load Test DataLoader
        try:
            _, test_loader = get_dataloader(
                dataset_name=dataset_name,
                class_name=cls,
                data_dir=config.get("data_dir", "data"),
                image_size=image_size,
                test_batch_size=batch_size,
                num_workers=min(4, os.cpu_count() or 2),
                seed=config.get("seed", 42),
                max_samples=config.get("samples", -1)
            )
            total_test_samples = len(test_loader.dataset)
            logger.info(f"  Test samples loaded: {total_test_samples}")
        except Exception as e:
            logger.error(f"  Failed to load test dataset for '{cls}': {e}")
            continue

        # 2. Evaluate requested checkpoints
        for ck in eval_checkpoints:
            ckpt_path = os.path.join(save_dir, f"{dataset_name}_{cls}_{ck}.pth")
            if not os.path.exists(ckpt_path):
                logger.warning(f"  Checkpoint not found: {ckpt_path}. Skipping '{ck}'.")
                continue

            try:
                model = get_model(
                    model_name=model_name,
                    training_type=training_type,
                    mode="both",
                    num_classes=2,
                    image_size=image_size,
                    device=device,
                    checkpoint_path=ckpt_path
                )

                t0 = time.time()
                metrics = evaluate_clean_model(
                    model=model,
                    data_loader=test_loader,
                    device=device,
                    top_k=top_k,
                    patches_per_side=patches_per_side
                )
                dur = time.time() - t0

                results["classes"][cls][ck] = metrics
                logger.info(
                    f"  [{ck.upper():4s}] Acc: {metrics['accuracy']:6.2f}% | "
                    f"Normal: {metrics['normal_acc']:6.2f}% | "
                    f"Anom: {metrics['anomaly_acc']:6.2f}% | "
                    f"F1: {metrics['f1']:5.2f}% | "
                    f"Img AUC: {metrics['image_auroc']:6.2f}% | "
                    f"Pix AUC: {metrics['pixel_auroc']:6.2f}% ({dur:.2f}s)"
                )

                del model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            except Exception as e:
                import traceback
                logger.error(f"  Error evaluating '{ck}' on '{cls}': {e}")
                logger.error(traceback.format_exc())

        # If evaluating both, log the immediate delta
        if checkpoint_type == "both" and "wa" in results["classes"][cls] and "last" in results["classes"][cls]:
            delta = results["classes"][cls]["wa"]["accuracy"] - results["classes"][cls]["last"]["accuracy"]
            sign = "+" if delta > 0 else ""
            logger.info(f"  >> WA Advantage over Last: {sign}{delta:.2f}% Clean Accuracy")

    # 3. Compute Aggregate Mean Metrics across all classes
    logger.info("\n" + "=" * 78)
    logger.info("AGGREGATE BENCHMARK RESULTS")
    logger.info("=" * 78)

    for ck in eval_checkpoints:
        class_metrics = [results["classes"][c][ck] for c in results["classes"] if ck in results["classes"][c]]
        if not class_metrics:
            continue

        mean_metrics = {
            "accuracy": float(round(np.mean([m["accuracy"] for m in class_metrics]), 2)),
            "normal_acc": float(round(np.mean([m["normal_acc"] for m in class_metrics]), 2)),
            "anomaly_acc": float(round(np.mean([m["anomaly_acc"] for m in class_metrics]), 2)),
            "f1": float(round(np.mean([m["f1"] for m in class_metrics]), 2)),
            "image_auroc": float(round(np.mean([m["image_auroc"] for m in class_metrics]), 2)),
            "pixel_auroc": float(round(np.mean([m["pixel_auroc"] for m in class_metrics]), 2)),
            "count": len(class_metrics)
        }
        results["mean"][ck] = mean_metrics

        logger.info(
            f"MEAN [{ck.upper():4s}] (across {len(class_metrics)} classes): "
            f"Acc: {mean_metrics['accuracy']:6.2f}% | "
            f"Normal Acc: {mean_metrics['normal_acc']:6.2f}% | "
            f"Anomaly Acc: {mean_metrics['anomaly_acc']:6.2f}% | "
            f"F1: {mean_metrics['f1']:5.2f}% | "
            f"Img AUROC: {mean_metrics['image_auroc']:6.2f}% | "
            f"Pix AUROC: {mean_metrics['pixel_auroc']:6.2f}%"
        )

    if checkpoint_type == "both" and "wa" in results["mean"] and "last" in results["mean"]:
        overall_delta = results["mean"]["wa"]["accuracy"] - results["mean"]["last"]["accuracy"]
        sign = "+" if overall_delta > 0 else ""
        logger.info(f"OVERALL WA ACCURACY GAIN: {sign}{overall_delta:.2f}%")

    total_eval_time = time.time() - start_eval_time
    logger.info(f"\nEvaluation finished in {total_eval_time:.1f}s ({total_eval_time / 60:.2f} mins).")

    # 4. Save JSON Report
    if args.output_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        logger.info(f"Saved JSON evaluation results to: {args.output_json}")

    # 5. Save Markdown Report
    if args.output_md:
        os.makedirs(os.path.dirname(os.path.abspath(args.output_md)), exist_ok=True)
        md_content = format_markdown_report(results, dataset_name, model_name, training_type)
        with open(args.output_md, "w", encoding="utf-8") as f:
            f.write(md_content)
        logger.info(f"Saved Markdown evaluation report to: {args.output_md}")

    logger.info("=" * 78 + "\n")
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate Clean Accuracy and AUROC for Trained WRN Defense Models"
    )
    parser = add_common_cli_arguments(parser)
    parser.add_argument("--checkpoint_type", type=str, default="both",
                        choices=["wa", "last", "both"],
                        help="Checkpoint variant to evaluate: 'wa' (Weight Averaged), 'last' (Final epoch), or 'both'.")
    parser.add_argument("--log_file", type=str, default="logs/eval_clean_wrn_visa.log",
                        help="Path to persistent log file for recording evaluation output.")
    parser.add_argument("--output_json", type=str, default="results/clean_accuracy_wrn_visa.json",
                        help="Output path for JSON results file.")
    parser.add_argument("--output_md", type=str, default="results/clean_accuracy_wrn_visa.md",
                        help="Output path for Markdown summary report.")

    args = parser.parse_args()
    run_evaluation(args)


if __name__ == "__main__":
    main()
