"""
Unified Defense Expert Wrapper & Model Factory
==============================================
Standardizes model interfaces for both differentiable adversarial attacks
and game-theoretic ensembling. Supports seamless switching between
Image-level classification and Patch-level anomaly detection.
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Any
from sklearn.metrics import roc_curve

from configs.default_config import DEFAULT_CONFIG
from .model_utils import load_model_weights
from .wideresnet import build_wrn_model, build_ramp_model
from .dino_patchguard import build_dino_model
from datasets.utils import get_auc


class ExpertWrapper(nn.Module):
    """
    Standardized wrapper around a defense expert.
    Functions as a regular nn.Module with full autograd gradient support for attacks,
    while offering high-level evaluation helpers for GaME.
    """
    def __init__(self,
                 model_name: str,
                 model: nn.Module,
                 mode: str = DEFAULT_CONFIG["mode"],
                 device: str = DEFAULT_CONFIG["device"],
                 triage_mode: str = DEFAULT_CONFIG["triage_mode"]):
        super().__init__()
        self.model_name = model_name
        self.model = model
        self.mode = mode
        self.device = device
        self.triage_mode = triage_mode
        self.set_mode(mode)
        self.to(device)

    def set_mode(self, mode: str):
        """Sets output mode: 'image', 'patch', or 'both'."""
        assert mode in ["image", "patch", "both"], f"Invalid mode: {mode}"
        self.mode = mode
        if hasattr(self.model, "set_mode"):
            self.model.set_mode(mode)

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            if "model" in self.__dict__ and hasattr(self.__dict__["model"], name):
                return getattr(self.__dict__["model"], name)
            raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")

    def forward(self, x: torch.Tensor, *args, **kwargs):
        """
        Differentiable forward pass for both clean inference and attack gradient tracking.
        Expects images in [0, 1].
        """
        x = x.to(self.device)
        return self.model(x, *args, **kwargs)

    def get_attention_regularization_loss(self, *args, **kwargs) -> Optional[torch.Tensor]:
        """Delegates to the base model; None if the architecture has no attention regularizer."""
        if hasattr(self.model, "get_attention_regularization_loss"):
            return self.model.get_attention_regularization_loss(*args, **kwargs)
        return None

    @property
    def supports_attention_reg(self) -> bool:
        return (hasattr(self.model, "get_attention_regularization_loss")
                and bool(getattr(self.model, "supports_attention_reg", True)))

    @torch.no_grad()
    def predict(self, x: torch.Tensor):
        """Inference method returning predictions without autograd graph."""
        self.eval()
        return self(x)

    @torch.no_grad()
    def evaluate_dataloader(self, data_loader, top_k: int = DEFAULT_CONFIG["top_k_patch"], patches_per_side: int = None) -> Dict[str, Any]:
        """
        Evaluates the model over an entire DataLoader.
        Returns accuracy, confusion matrix, F1, normal/anomaly accuracy,
        and AUROC metrics depending on mode.
        """
        self.eval()
        total_samples = 0
        correct_samples = 0
        tp, fp, tn, fn = 0, 0, 0, 0

        test_scores = []
        test_labels = []
        test_masks = []
        test_logits = []

        for batch in data_loader:
            images = batch[0].to(self.device)
            labels = batch[1].to(self.device)
            masks = batch[2].to(self.device)

            out = self(images)
            if isinstance(out, tuple):
                logits, patch_scores = out
            elif self.mode == "image":
                logits, patch_scores = out, None
            else:
                logits, patch_scores = None, out

            if logits is not None:
                preds = logits.argmax(dim=-1)
                correct_samples += (preds == labels).sum().item()
                total_samples += images.size(0)
                test_logits.append(logits.cpu())
                for p, y in zip(preds.view(-1), labels.view(-1)):
                    pi, yi = int(p.item()), int(y.item())
                    if yi == 1 and pi == 1: tp += 1
                    elif yi == 0 and pi == 1: fp += 1
                    elif yi == 0 and pi == 0: tn += 1
                    elif yi == 1 and pi == 0: fn += 1

            if patch_scores is not None:
                test_scores.append(patch_scores.cpu())
                test_labels.append(labels.cpu())
                test_masks.append(masks.cpu())

        metrics: Dict[str, Any] = {}

        if self.mode in ["image", "both"]:
            acc = (correct_samples / total_samples * 100.0) if total_samples > 0 else 0.0
            normal_total = tn + fp
            anomaly_total = tp + fn
            normal_acc = (tn / normal_total * 100.0) if normal_total > 0 else 0.0
            anomaly_acc = (tp / anomaly_total * 100.0) if anomaly_total > 0 else 0.0
            precision = (tp / (tp + fp) * 100.0) if (tp + fp) > 0 else 0.0
            recall = (tp / (tp + fn) * 100.0) if (tp + fn) > 0 else 0.0
            f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

            metrics.update({
                "accuracy": round(acc, 2),
                "normal_acc": round(normal_acc, 2),
                "anomaly_acc": round(anomaly_acc, 2),
                "precision": round(precision, 2),
                "recall": round(recall, 2),
                "f1": round(f1, 2),
                "total_samples": total_samples,
                "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
            })

            # Calibrated logit difference thresholding
            if len(test_logits) > 0 and len(test_labels) > 0:
                try:
                    all_logits = torch.cat(test_logits, dim=0)
                    all_labels = torch.cat(test_labels, dim=0).view(-1).numpy()
                    logit_diff = (all_logits[:, 1] - all_logits[:, 0]).numpy()
                    fpr_l, tpr_l, thresh_l = roc_curve(all_labels, logit_diff)
                    opt_l_idx = int(np.argmax(tpr_l - fpr_l))
                    opt_l_th = float(thresh_l[opt_l_idx])
                    pred_cal_l = (logit_diff >= opt_l_th).astype(int)
                    metrics["calibrated_logit_acc"] = round(float(np.mean(pred_cal_l == all_labels) * 100.0), 2)
                    metrics["calibrated_logit_th"] = round(opt_l_th, 4)
                except (ValueError, RuntimeError):
                    # Skipped if test split contains only a single class (e.g. normal only)
                    pass

        if self.mode in ["patch", "both"] and len(test_scores) > 0:
            pps = patches_per_side or getattr(self.model, "patches_per_side", 16)
            img_auc, pix_auc = get_auc(
                test_scores, test_labels, test_masks,
                patches_per_side=pps, top_k=top_k
            )
            metrics["image_auroc"] = round(img_auc * 100.0, 2)
            metrics["pixel_auroc"] = round(pix_auc * 100.0, 2)

            # Spatial Top-k Patch-Pooled Triage Evaluation
            try:
                scores_cat = torch.cat(test_scores, dim=0)
                labels_cat = torch.cat(test_labels, dim=0).view(-1).numpy()
                k_act = min(top_k, scores_cat.shape[1])
                topk_vals, _ = torch.topk(scores_cat, k=k_act, dim=1)
                pred_topk_scores = torch.mean(topk_vals, dim=1).numpy()

                fpr_p, tpr_p, threshs_p = roc_curve(labels_cat, pred_topk_scores)
                opt_p_idx = int(np.argmax(tpr_p - fpr_p))
                opt_p_th = float(threshs_p[opt_p_idx])

                pred_topk = (pred_topk_scores >= opt_p_th).astype(int)
                topk_acc = float(np.mean(pred_topk == labels_cat) * 100.0)
                norm_tot = int(np.sum(labels_cat == 0))
                anom_tot = int(np.sum(labels_cat == 1))
                topk_norm_acc = float(np.mean(pred_topk[labels_cat == 0] == 0) * 100.0) if norm_tot > 0 else 0.0
                topk_anom_acc = float(np.mean(pred_topk[labels_cat == 1] == 1) * 100.0) if anom_tot > 0 else 0.0

                topk_tp = int(np.sum((pred_topk == 1) & (labels_cat == 1)))
                topk_fp = int(np.sum((pred_topk == 1) & (labels_cat == 0)))
                topk_prec = (topk_tp / (topk_tp + topk_fp) * 100.0) if (topk_tp + topk_fp) > 0 else 0.0
                topk_rec = topk_anom_acc
                topk_f1 = (2 * topk_prec * topk_rec / (topk_prec + topk_rec)) if (topk_prec + topk_rec) > 0 else 0.0

                metrics.update({
                    "topk_accuracy": round(topk_acc, 2),
                    "topk_normal_acc": round(topk_norm_acc, 2),
                    "topk_anomaly_acc": round(topk_anom_acc, 2),
                    "topk_precision": round(topk_prec, 2),
                    "topk_recall": round(topk_rec, 2),
                    "topk_f1": round(topk_f1, 2),
                    "topk_threshold": round(opt_p_th, 4),
                })

                if getattr(self, "triage_mode", "both") == "topk":
                    metrics["head_accuracy"] = metrics["accuracy"]
                    metrics["accuracy"] = metrics["topk_accuracy"]
                    metrics["normal_acc"] = metrics["topk_normal_acc"]
                    metrics["anomaly_acc"] = metrics["topk_anomaly_acc"]
                    metrics["f1"] = metrics["topk_f1"]
            except (ValueError, RuntimeError):
                # Skipped if test split contains only a single class
                pass

        return metrics



def get_model(model_name: str = DEFAULT_CONFIG["model_name"],
              training_type: str = DEFAULT_CONFIG["training_type"],
              mode: str = DEFAULT_CONFIG["mode"],
              num_classes: int = DEFAULT_CONFIG["num_classes"],
              image_size: int = DEFAULT_CONFIG["image_size"],
              device: str = DEFAULT_CONFIG["device"],
              gradient_checkpointing: bool = DEFAULT_CONFIG["gradient_checkpointing"],
              checkpoint_path: Optional[str] = None,
              pretrained: bool = DEFAULT_CONFIG["pretrained"],
              pretrained_path: Optional[str] = DEFAULT_CONFIG["pretrained_path"],
              triage_mode: str = DEFAULT_CONFIG["triage_mode"],
              strict: bool = True,
              key_map: Optional[dict] = None,
              allow_missing=(),
              **model_kwargs) -> ExpertWrapper:
    """
    Factory function to instantiate, optionally load, and wrap any defense model.
    Supported model architectures: 'wrn', 'dino', 'cait'
    Supported adversarial training types: 'standard', 'ramp'
    """
    model_name = model_name.lower()
    training_type = training_type.lower()
    patches_per_side = image_size // DEFAULT_CONFIG["patch_size"]

    if model_name in ["wrn", "wideresnet"]:
        if training_type == "standard":
            base_model = build_wrn_model(
                num_classes=num_classes,
                patches_per_side=patches_per_side,
                mode=mode,
                gradient_checkpointing=gradient_checkpointing,
                device=device,
                pretrained=pretrained,
                pretrained_path=pretrained_path,
                **{k: v for k, v in model_kwargs.items() if k.startswith("wrn_")},
            )
            display_name = "WRN"
        elif training_type == "ramp":
            base_model = build_ramp_model(
                num_classes=num_classes,
                patches_per_side=patches_per_side,
                mode=mode,
                gradient_checkpointing=gradient_checkpointing,
                device=device,
                pretrained=pretrained,
                pretrained_path=pretrained_path,
                **{k: v for k, v in model_kwargs.items() if k.startswith("wrn_")},
            )
            display_name = "WRN-RAMP"
        else:
            raise ValueError(f"Unknown training_type '{training_type}' for WRN. Must be 'standard' or 'ramp'.")

    elif model_name in ["dino", "patchguard"]:
        # dino_hf_path / dino_freeze -> build_dino_model(hf_path=..., freeze=...)
        dino_kwargs = {k[len("dino_"):]: v for k, v in model_kwargs.items()
                       if k.startswith("dino_") and v is not None}
        base_model = build_dino_model(
            image_size=image_size,
            mode=mode,
            pretrained=pretrained,
            device=device,
            **dino_kwargs,
        )
        display_name = "DINO-RAMP" if training_type == "ramp" else "DINO"

    elif model_name == "cait":
        raise NotImplementedError("CaiT model architecture is not yet implemented.")

    else:
        raise ValueError(f"Unknown model_name '{model_name}'. Must be 'wrn', 'dino', or 'cait'.")

    if checkpoint_path:
        # A requested-but-missing checkpoint is an error, not a silent fallback to random weights.
        load_model_weights(base_model, checkpoint_path, device=device, strict=strict,
                           key_map=key_map, allow_missing=allow_missing)

    return ExpertWrapper(
        model_name=display_name,
        model=base_model,
        mode=mode,
        device=device,
        triage_mode=triage_mode
    )
