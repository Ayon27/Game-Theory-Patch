#!/usr/bin/env python3
"""
Adversarial Robustness Evaluation CLI: PatchGuard-Aligned Benchmark
===================================================================
Evaluates model robustness under test-time adversarial attacks, mirroring
the exact evaluation protocol in PatchGuard (Nafez et al., CVPR 2025):
  - L_inf PGD Attack with epsilon = 8/255
  - Patch-level adversarial loss (PatchAttackLoss): maximizes false alarms on
    normal regions while suppressing anomaly scores on genuine defect regions.
  - Image-level AUROC (Top-k patch pooling, k=5) & Pixel-level AUROC.
  - Compares Clean vs. Adversarial performance across all target classes.

Usage:
    python run_eval_adv.py --dataset visa --class_name candle --model_name dino --steps 20
    python run_eval_adv.py --dataset visa --class_name all --model_name dino --steps 20
    python run_eval_adv.py --dataset visa --class_name all --model_name wrn --steps 20
"""

import os
import sys
import time
import argparse
import traceback
from pathlib import Path
from typing import Dict, Any

import torch
import numpy as np
from sklearn.metrics import roc_curve

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.default_config import add_common_cli_arguments, parse_and_merge_config, DEFAULT_CONFIG
from datasets.utils import get_dataloader, patchify, label_patch, get_auc
from models.model_wrapper import get_model
from attacks.attack_suite import generate_pgd_adversarial
from utils import resolve_target_classes, cleanup_gpu, setup_logger


def evaluate_model_clean_and_adv(model,
                                 test_loader,
                                 device: str,
                                 epsilon: float = 8.0 / 255.0,
                                 steps: int = 20,
                                 step_size: float = None,
                                 top_k: int = 5,
                                 patch_size: int = 14,
                                 mode: str = "both") -> Dict[str, float]:
    """
    Evaluates both clean and adversarial performance across a test DataLoader.
    Generates PatchGuard-aligned PGD-Linf perturbations using PatchAttackLoss.
    """
    model.eval()
    patches_per_side = getattr(model, "patches_per_side", 16)
    step_size = step_size or (2.5 * epsilon / max(steps, 1))

    clean_scores, adv_scores = [], []
    clean_logits_list, adv_logits_list = [], []
    all_labels, all_masks = [], []

    for batch in test_loader:
        clean_images = batch[0].to(device)
        labels = batch[1].to(device)
        masks = batch[2].to(device)

        # Convert pixel masks to patch masks for PatchAttackLoss
        if masks.dim() == 3:
            mask_4d = masks.unsqueeze(1)
        else:
            mask_4d = masks
        patch_masks = label_patch(patchify(mask_4d, patch_size=patch_size)).to(device)

        # 1. Clean forward pass
        with torch.no_grad():
            out_clean = model(clean_images)
            if isinstance(out_clean, tuple):
                l_c, s_c = out_clean
            elif mode == "image":
                l_c, s_c = out_clean, None
            else:
                l_c, s_c = None, out_clean

            if l_c is not None:
                clean_logits_list.append(l_c.cpu())
            if s_c is not None:
                clean_scores.append(s_c.cpu())

        # 2. Generate Adversarial Perturbation (PatchGuard PGD-Linf)
        adv_images = generate_pgd_adversarial(
            model=model,
            images=clean_images,
            labels=labels,
            masks=patch_masks,
            epsilon=epsilon,
            steps=steps,
            step_size=step_size,
            mode=mode,
            norm="linf",
            random_start=True
        )

        # 3. Adversarial forward pass
        with torch.no_grad():
            out_adv = model(adv_images)
            if isinstance(out_adv, tuple):
                l_a, s_a = out_adv
            elif mode == "image":
                l_a, s_a = out_adv, None
            else:
                l_a, s_a = None, out_adv

            if l_a is not None:
                adv_logits_list.append(l_a.cpu())
            if s_a is not None:
                adv_scores.append(s_a.cpu())

        all_labels.append(labels.cpu())
        all_masks.append(masks.cpu())

    metrics: Dict[str, float] = {}

    # Calculate AUROC metrics
    if len(clean_scores) > 0:
        c_img_auc, c_pix_auc = get_auc(clean_scores, all_labels, all_masks, patches_per_side=patches_per_side, top_k=top_k)
        a_img_auc, a_pix_auc = get_auc(adv_scores, all_labels, all_masks, patches_per_side=patches_per_side, top_k=top_k)

        metrics["clean_image_auroc"] = round(c_img_auc * 100.0, 2)
        metrics["clean_pixel_auroc"] = round(c_pix_auc * 100.0, 2)
        metrics["adv_image_auroc"] = round(a_img_auc * 100.0, 2)
        metrics["adv_pixel_auroc"] = round(a_pix_auc * 100.0, 2)

        # Top-k classification accuracy
        labels_cat = torch.cat(all_labels, dim=0).view(-1).numpy()
        c_scores_cat = torch.cat(clean_scores, dim=0)
        a_scores_cat = torch.cat(adv_scores, dim=0)

        k_act = min(top_k, c_scores_cat.shape[1])
        c_topk_scores = torch.mean(torch.topk(c_scores_cat, k=k_act, dim=1)[0], dim=1).numpy()
        a_topk_scores = torch.mean(torch.topk(a_scores_cat, k=k_act, dim=1)[0], dim=1).numpy()

        fpr_c, tpr_c, thresh_c = roc_curve(labels_cat, c_topk_scores)
        opt_idx = int(np.argmax(tpr_c - fpr_c))
        opt_th = float(thresh_c[opt_idx])

        c_topk_pred = (c_topk_scores >= opt_th).astype(int)
        a_topk_pred = (a_topk_scores >= opt_th).astype(int)

        metrics["clean_topk_acc"] = round(float(np.mean(c_topk_pred == labels_cat) * 100.0), 2)
        metrics["adv_topk_acc"] = round(float(np.mean(a_topk_pred == labels_cat) * 100.0), 2)

    return metrics


def run_adversarial_evaluation(args):
    config = parse_and_merge_config(args)
    dataset_name = config.get("dataset", DEFAULT_CONFIG["dataset"]).lower()
    model_name = config.get("model_name", DEFAULT_CONFIG["model_name"]).lower()
    training_type = config.get("training_type", DEFAULT_CONFIG["training_type"]).lower()
    image_size = config.get("image_size", DEFAULT_CONFIG["image_size"])
    test_batch_size = config.get("test_batch_size", DEFAULT_CONFIG["test_batch_size"])
    device = config.get("device", DEFAULT_CONFIG["device"])
    checkpoint_dir = config.get("checkpoint_dir", DEFAULT_CONFIG["checkpoint_dir"])
    checkpoint_type = getattr(args, "checkpoint_type", "last").lower()
    epsilon = getattr(args, "epsilon", 8.0 / 255.0)
    steps = getattr(args, "steps", 20)
    step_size = getattr(args, "step_size", None)
    default_ss = DEFAULT_CONFIG.get("step_size", 2.0 / 255.0)
    if step_size is None or (abs(step_size - default_ss) < 1e-7 and steps != 20):
        step_size = (2.5 * epsilon) / max(steps, 1)
    patch_size = config.get("patch_size", DEFAULT_CONFIG["patch_size"])
    top_k = config.get("top_k_patch", DEFAULT_CONFIG["top_k_patch"])

    logger = setup_logger("adv_eval", log_file=getattr(args, "log_file", None))
    target_classes = resolve_target_classes(config, getattr(args, "classes", None))

    eps_str = f"{epsilon * 255:.1f}/255"

    logger.info("=" * 80)
    logger.info("ADVERSARIAL BENCHMARK EVALUATION")
    logger.info(f"Dataset: {dataset_name.upper()} | Model: {model_name.upper()} ({training_type.upper()}) | Device: {device}")
    logger.info(f"Attack: PGD-Linf | Epsilon: {eps_str} | Steps: {steps} | Step Size: {step_size:.6f} ({step_size*255:.3f}/255) | Top-K: {top_k}")
    logger.info(f"Target Classes ({len(target_classes)}): {target_classes}")
    logger.info("=" * 80)

    save_dir = os.path.join(checkpoint_dir, model_name)
    alt_dir = os.path.join(checkpoint_dir, training_type, model_name)

    results: Dict[str, Any] = {
        "dataset": dataset_name, "model_name": model_name,
        "training_type": training_type, "checkpoint_type": checkpoint_type,
        "epsilon": eps_str, "steps": steps, "top_k": top_k,
        "classes": {}, "mean": {}
    }

    start_eval_time = time.time()

    for idx, cls in enumerate(target_classes, start=1):
        logger.info(f"\n[{idx}/{len(target_classes)}] Evaluating class: {cls.upper()}")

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

        ckpt_path = os.path.join(save_dir, f"{dataset_name}_{cls}_{checkpoint_type}.pth")
        if not os.path.exists(ckpt_path):
            alt_path = os.path.join(alt_dir, f"{dataset_name}_{cls}_{checkpoint_type}.pth")
            if os.path.exists(alt_path):
                ckpt_path = alt_path
            else:
                logger.warning(f"  Checkpoint not found: {ckpt_path}. Skipping.")
                continue

        try:
            model = get_model(
                model_name=model_name, training_type=training_type,
                mode="both", num_classes=config.get("num_classes", DEFAULT_CONFIG["num_classes"]),
                image_size=image_size, device=device, checkpoint_path=ckpt_path,
                pretrained=config.get("pretrained", DEFAULT_CONFIG["pretrained"]),
                triage_mode=config.get("triage_mode", DEFAULT_CONFIG["triage_mode"])
            )

            t0 = time.time()
            metrics = evaluate_model_clean_and_adv(
                model=model, test_loader=test_loader, device=device,
                epsilon=epsilon, steps=steps, step_size=step_size,
                top_k=top_k, patch_size=patch_size, mode="both"
            )
            dur = time.time() - t0

            results["classes"][cls] = metrics
            logger.info(
                f"  [{cls.upper()}] "
                f"Clean Img AUC: {metrics.get('clean_image_auroc', 0):6.2f}% | Adv Img AUC: {metrics.get('adv_image_auroc', 0):6.2f}% | "
                f"Clean Pix AUC: {metrics.get('clean_pixel_auroc', 0):6.2f}% | Adv Pix AUC: {metrics.get('adv_pixel_auroc', 0):6.2f}% | "
                f"Clean Acc: {metrics.get('clean_topk_acc', 0):6.2f}% | Adv Acc: {metrics.get('adv_topk_acc', 0):6.2f}% ({dur:.1f}s)"
            )

            del model
            cleanup_gpu()

        except Exception as e:
            logger.error(f"  Error evaluating '{cls}': {e}")
            logger.error(traceback.format_exc())

    # Aggregate mean metrics
    logger.info("\n" + "=" * 80)
    logger.info("AGGREGATE BENCHMARK RESULTS")

    metric_keys = ["clean_image_auroc", "adv_image_auroc", "clean_pixel_auroc", "adv_pixel_auroc", "clean_topk_acc", "adv_topk_acc"]
    class_metrics = [results["classes"][c] for c in results["classes"] if "clean_image_auroc" in results["classes"][c]]

    if class_metrics:
        mean_metrics = {k: round(float(np.mean([m.get(k, 0) for m in class_metrics])), 2) for k in metric_keys}
        mean_metrics["count"] = len(class_metrics)
        results["mean"] = mean_metrics

        d_img_m = mean_metrics['adv_image_auroc'] - mean_metrics['clean_image_auroc']
        d_pix_m = mean_metrics['adv_pixel_auroc'] - mean_metrics['clean_pixel_auroc']

        logger.info(
            f"MEAN ({len(class_metrics)} classes): "
            f"Clean Img: {mean_metrics['clean_image_auroc']:6.2f}% -> Adv Img: {mean_metrics['adv_image_auroc']:6.2f}% ({d_img_m:+.2f}%) | "
            f"Clean Pix: {mean_metrics['clean_pixel_auroc']:6.2f}% -> Adv Pix: {mean_metrics['adv_pixel_auroc']:6.2f}% ({d_pix_m:+.2f}%)"
        )

    total_eval_time = time.time() - start_eval_time
    logger.info(f"\nAdversarial evaluation finished in {total_eval_time:.1f}s ({total_eval_time / 60:.2f} mins).")

    logger.info("=" * 80 + "\n")
    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate Clean and Adversarial AUROC Aligned with PatchGuard")
    parser = add_common_cli_arguments(parser)
    parser.add_argument("--checkpoint_type", type=str, default="last", choices=["wa", "last"],
                        help="Checkpoint variant to evaluate.")
    parser.add_argument("--epsilon", type=float, default=8.0 / 255.0, help="Perturbation budget (default: 8/255).")
    parser.add_argument("--steps", type=int, default=20, help="Number of PGD attack iterations.")
    parser.add_argument("--log_file", type=str, default=None)
    args = parser.parse_args()
    run_adversarial_evaluation(args)


if __name__ == "__main__":
    main()
