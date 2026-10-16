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


# Key remapping for PatchGuard's released checkpoints (rohban-lab/PatchGuard):
# their discriminator wraps the output Linear in nn.Sequential, and they have no image head.
PATCHGUARD_KEY_MAP = {"discriminator.output_layer.0.": "discriminator.output_layer."}
PATCHGUARD_ALLOW_MISSING = ("feature_extractor.mu", "feature_extractor.std", "image_head.")


def load_model_weights(model: nn.Module,
                       checkpoint_path: str,
                       device: str = "cpu",
                       strict: bool = True,
                       key_map: dict = None,
                       allow_missing=()) -> dict:
    """
    Loads a state_dict, stripping wrapper prefixes (module., model., expert.) and applying
    optional substring `key_map` replacements. Uses weights_only=True (CWE-502).

    strict=True raises if any key is missing or unexpected, except missing keys starting
    with a prefix in `allow_missing`. Silent partial loads are what let a randomly
    initialised output layer go unnoticed before.
    """
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found at {checkpoint_path}")

    data = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if isinstance(data, dict) and "model_state_dict" in data:
        raw_sd = data["model_state_dict"]
    elif isinstance(data, dict) and "state_dict" in data:
        raw_sd = data["state_dict"]
    else:
        raw_sd = data

    clean_sd = {}
    for k, v in raw_sd.items():
        clean_k = k
        for prefix in ["module.", "model.", "expert."]:
            if clean_k.startswith(prefix):
                clean_k = clean_k[len(prefix):]
        for old, new in (key_map or {}).items():
            clean_k = clean_k.replace(old, new)
        clean_sd[clean_k] = v

    res = model.load_state_dict(clean_sd, strict=False)
    missing = [k for k in res.missing_keys if not any(k.startswith(p) for p in allow_missing)]
    unexpected = list(res.unexpected_keys)
    if strict and (missing or unexpected):
        raise RuntimeError(
            f"State-dict mismatch loading {checkpoint_path} into {model.__class__.__name__}: "
            f"missing={missing[:10]}{'...' if len(missing) > 10 else ''} "
            f"unexpected={unexpected[:10]}{'...' if len(unexpected) > 10 else ''}"
        )
    print(f"Loaded weights into {model.__class__.__name__} from {checkpoint_path} "
          f"(missing={len(res.missing_keys)}, unexpected={len(unexpected)})")
    return {"missing": list(res.missing_keys), "unexpected": unexpected}
