"""
DINOv2 ViT Baseline (PatchGuard Architecture)
=============================================
Retained as the baseline expert in the defense pool.
Uses a frozen or fine-tuned DINOv2 Vision Transformer feature extractor
coupled with a spatial Transformer Discriminator.
"""

import math
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from configs.default_config import DEFAULT_CONFIG
from .model_utils import attention_weighted_pooling


def _attn_forward_wrapper(attn_obj):
    def forward_impl(x, attn_mask=None):
        B, N, C = x.shape
        qkv = attn_obj.qkv(x).reshape(B, N, 3, attn_obj.num_heads, C // attn_obj.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        attn = (q @ k.transpose(-2, -1)) * attn_obj.scale
        attn = attn.softmax(dim=-1)
        attn = attn_obj.attn_drop(attn)
        attn_obj.attn_map = attn
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = attn_obj.proj(x)
        x = attn_obj.proj_drop(x)
        return x
    return forward_impl


class DINOFeatureExtractor(nn.Module):
    def __init__(self,
                 hf_path: str = "vit_small_patch14_dinov2.lvd142m",
                 feature_layer_indices: list = None,
                 reg_layer_indices: list = None,
                 image_size: int = DEFAULT_CONFIG["image_size"],
                 pretrained: bool = DEFAULT_CONFIG["pretrained"],
                 device: str = DEFAULT_CONFIG["device"]):
        super().__init__()
        self.feature_layer_indices = feature_layer_indices or [12]
        self.reg_layer_indices = reg_layer_indices or [6, 9, 12]

        mean = [0.485, 0.456, 0.406]
        std = [0.229, 0.224, 0.225]
        self.register_buffer("mu", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))

        self.pretrained_model = timm.create_model(
            hf_path,
            pretrained=pretrained,
            num_classes=0,
            img_size=image_size
        )

        self.embed_dim = len(self.feature_layer_indices) * self.pretrained_model.embed_dim
        self.patch_size = self.pretrained_model.patch_embed.patch_size[0]
        self.num_patches = (image_size // self.patch_size) ** 2
        self.start_index = 1

        indices = set(self.feature_layer_indices + self.reg_layer_indices)
        for i in indices:
            if i - 1 < len(self.pretrained_model.blocks):
                self.pretrained_model.blocks[i - 1].attn.forward = _attn_forward_wrapper(
                    self.pretrained_model.blocks[i - 1].attn
                )

    def forward(self, x: torch.Tensor, use_reg: bool = False):
        x = (x - self.mu) / self.std
        x = self.pretrained_model.patch_embed(x)
        x = self.pretrained_model._pos_embed(x)
        x = self.pretrained_model.patch_drop(x)
        x = self.pretrained_model.norm_pre(x)

        out = []
        attention_weights = []

        for idx, layer in enumerate(self.pretrained_model.blocks, start=1):
            x = layer(x)
            if idx in self.feature_layer_indices:
                features_layer = self.pretrained_model.norm(x[:, self.start_index:, :])
                out.append(features_layer)

            if use_reg and idx in self.reg_layer_indices:
                attention_map = layer.attn.attn_map
                attention_weights.append(attention_map[:, :, 1:, 1:])

            if idx == max(self.feature_layer_indices):
                break

        features = torch.cat(out, dim=-1)
        return (features, attention_weights) if use_reg else (features, None)


class AttentionBlock(nn.Module):
    def __init__(self, embed_dim: int, hidden_dim: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        self.layer_norm_1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.linear = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim)
        )
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn_out, _ = self.attn(x, x, x)
        x = self.layer_norm_1(x + self.dropout1(attn_out))
        x = x + self.dropout2(self.linear(x))
        return x


class DINODiscriminator(nn.Module):
    def __init__(self, embed_dim: int, hidden_dim: int, num_patches: int, num_layers: int = 1, num_heads: int = 4, dropout: float = 0.2):
        super().__init__()
        self.transformer_encoder = nn.Sequential(
            *[AttentionBlock(embed_dim, hidden_dim, num_heads, dropout=dropout) for _ in range(num_layers)]
        )
        self.output_layer = nn.Linear(embed_dim, 1)
        self.positional_encodings = nn.Parameter(torch.randn(num_patches, embed_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.positional_encodings.unsqueeze(0)
        x = self.transformer_encoder(x)
        x = self.output_layer(x).squeeze(-1)
        return x


class DINOPatchGuard(nn.Module):
    """
    DINOv2 ViT + Transformer Discriminator Baseline Model.
    Supports both patch-level anomaly scores and calibrated image-level logits.
    """
    def __init__(self,
                 hf_path: str = 'vit_small_patch14_dinov2.lvd142m',
                 image_size: int = DEFAULT_CONFIG["image_size"],
                 hidden_dim: int = 2048,
                 dsc_layers: int = 1,
                 dsc_heads: int = 4,
                 mode: str = DEFAULT_CONFIG["mode"],
                 pretrained: bool = DEFAULT_CONFIG["pretrained"],
                 device: str = DEFAULT_CONFIG["device"]):
        super().__init__()
        self.mode = mode
        self.device = device
        self.feature_extractor = DINOFeatureExtractor(
            hf_path=hf_path,
            feature_layer_indices=[12],
            reg_layer_indices=[6, 9, 12],
            image_size=image_size,
            pretrained=pretrained,
            device=device
        )
        embed_dim = self.feature_extractor.embed_dim
        self.num_patches = self.feature_extractor.num_patches
        self.patch_size = self.feature_extractor.patch_size
        self.patches_per_side = int(math.isqrt(self.num_patches))

        self.discriminator = DINODiscriminator(
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            num_patches=self.num_patches,
            num_layers=dsc_layers,
            num_heads=dsc_heads,
            dropout=0.2
        )

        # Image classification linear head from pooled patch embeddings
        self.image_head = nn.Linear(embed_dim, 2)

        # In the original PatchGuard, the backbone is fine-tuned for adversarial robustness.
        # We freeze only the base patch embedding and positional embeddings to preserve low-level tokenization.
        if pretrained:
            for param in self.feature_extractor.pretrained_model.patch_embed.parameters():
                param.requires_grad = False
            if hasattr(self.feature_extractor.pretrained_model, 'pos_embed'):
                self.feature_extractor.pretrained_model.pos_embed.requires_grad = False

    def set_mode(self, mode: str):
        assert mode in ["image", "patch", "both"], f"Unknown mode: {mode}"
        self.mode = mode

    def forward(self, x: torch.Tensor, use_reg: bool = False):
        embeddings, attn_weights = self.feature_extractor(x, use_reg)
        self.last_attn_weights = attn_weights if use_reg else None
        patch_scores = self.discriminator(embeddings)

        # Image-level calibration: Attention Pooling using patch scores
        logits = attention_weighted_pooling(embeddings, patch_scores, self.image_head)

        if self.mode == "image":
            return logits
        elif self.mode == "patch":
            return patch_scores
        else:
            return logits, patch_scores

    # Per-layer weights of PatchGuard's public KL-to-uniform regularizer (layers 6, 9, 12).
    KL_UNIFORM_COEFS = (0.005, 0.01, 0.05)

    def get_attention_regularization_loss(self, reg_type: str = "kl_uniform", delta: float = None) -> torch.Tensor:
        """
        Attention-degree regularizer on the attention maps cached by the last
        forward(x, use_reg=True). Must be read BEFORE any other forward pass, which
        overwrites the cache.

        kl_uniform   : PatchGuard public code (rohban-lab/PatchGuard loss.py, reg_type="KL_divergence"):
                       sum_l c_l * kl_div(log A_l, U, reduction='mean'), c = (0.005, 0.01, 0.05).
        relu_uniform : (1/L) sum_l N * mean ReLU(1/N - A_l) (previous implementation in this repo).
        inv_mass     : PatchGuard paper Eq. 4: 1 / sum A * 1(A <= delta), averaged over the batch.
        """
        weights = getattr(self, "last_attn_weights", None)
        if not weights:
            raise RuntimeError("No cached attention maps: call forward(x, use_reg=True) immediately before.")
        n = weights[0].shape[-1]
        delta = delta if delta is not None else 1.0 / n
        reg = 0.0
        for i, w in enumerate(weights):
            w = w.float()  # [B, H, N, N]
            if reg_type == "kl_uniform":
                coef = self.KL_UNIFORM_COEFS[i] if i < len(self.KL_UNIFORM_COEFS) else self.KL_UNIFORM_COEFS[-1]
                reg = reg + coef * F.kl_div(torch.log(w + 1e-8), torch.full_like(w, 1.0 / n), reduction="mean")
            elif reg_type == "relu_uniform":
                reg = reg + F.relu(delta - w).mean() * n / len(weights)
            elif reg_type == "inv_mass":
                mass = (w * (w <= delta).float()).flatten(1).sum(1)
                reg = reg + (1.0 / (mass + 1e-8)).mean()
            else:
                raise ValueError(f"Unknown reg_type '{reg_type}'")
        return reg


def build_dino_model(image_size: int = DEFAULT_CONFIG["image_size"],
                     mode: str = DEFAULT_CONFIG["mode"],
                     pretrained: bool = DEFAULT_CONFIG["pretrained"],
                     device: str = DEFAULT_CONFIG["device"]) -> DINOPatchGuard:
    """Builds and returns the DINOv2 baseline model."""
    model = DINOPatchGuard(
        image_size=image_size,
        mode=mode,
        pretrained=pretrained,
        device=device
    )
    return model.to(device)
