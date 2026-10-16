"""
Model Utility Functions
=======================
Shared operations for model architectures including attention pooling
and robust checkpoint loading.
"""

import os
import torch
import torch.nn as nn


def attention_weighted_pooling(features: torch.Tensor,
                               patch_scores: torch.Tensor,
                               classification_head: nn.Module) -> torch.Tensor:
    """
    Attention pooling using patch anomaly probabilities.
    Calibrates image-level classification logits by weighting patch features
    with their predicted anomaly probabilities, preventing dilution via standard GAP.

    Args:
        features: Feature tensor of shape [B, C, H, W] or [B, N, C].
        patch_scores: Anomaly scores per patch of shape [B, N].
        classification_head: nn.Module (e.g. nn.Linear) to project pooled features to logits.

    Returns:
        Logits tensor of shape [B, num_classes].
    """
    if features.dim() == 4:
        # [B, C, H, W] -> [B, H*W, C]
        features = features.flatten(2).transpose(1, 2)
    patch_probs = torch.sigmoid(patch_scores).unsqueeze(-1)
    pooled = (features * patch_probs).sum(dim=1) / (patch_probs.sum(dim=1) + 1e-6)
    return classification_head(pooled)


def load_model_weights(model: nn.Module, checkpoint_path: str, device: str = "cpu"):
    """
    Robustly loads model state_dict handling various key prefixes (module., model., expert.).
    Uses weights_only=True for secure deserialization (CWE-502).
    """
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found at {checkpoint_path}")

    data = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if isinstance(data, dict):
        if "model_state_dict" in data:
            raw_sd = data["model_state_dict"]
        elif "state_dict" in data:
            raw_sd = data["state_dict"]
        else:
            raw_sd = data
    else:
        raw_sd = data

    clean_sd = {}
    for k, v in raw_sd.items():
        clean_k = k
        for prefix in ["module.", "model.", "expert."]:
            if clean_k.startswith(prefix):
                clean_k = clean_k[len(prefix):]
        clean_sd[clean_k] = v

    model.load_state_dict(clean_sd, strict=False)
    print(f"Loaded weights into {model.__class__.__name__} from {checkpoint_path}")
