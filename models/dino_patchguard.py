"""
DINOv2 ViT Baseline (PatchGuard Architecture)
=============================================
Retained as the baseline expert in the defense pool.
DINOv2 Vision Transformer feature extractor (pretrained or from scratch; backbone
freezing selectable with `freeze`) coupled with a spatial Transformer Discriminator.
"""

import math
import types

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from configs.default_config import DEFAULT_CONFIG
from .model_utils import attention_weighted_pooling

FREEZE_CHOICES = ("none", "embed", "backbone")


def _attn_forward_with_map(self, x, attn_mask=None):
    """
    Replacement for timm `Attention.forward` on the regularized layers.

    Bound per module with `types.MethodType`, so `copy.deepcopy` (EMA) rebinds it to the
    copied module. A closure would keep pointing at the original module's weights.

    `self.store_attn` is set by DINOFeatureExtractor.forward:
      False -> timm's own forward (fused SDPA when available); nothing is cached.
      True  -> explicit softmax attention (PatchGuard's formulation), cached in `self.attn_map`.
    """
    if not getattr(self, "store_attn", False):
        self.attn_map = None
        if attn_mask is None:
            return type(self).forward(self, x)
        return type(self).forward(self, x, attn_mask=attn_mask)
    B, N, C = x.shape
    qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
    q, k, v = qkv.unbind(0)
    q, k = self.q_norm(q), self.k_norm(k)
    attn = (q @ k.transpose(-2, -1)) * self.scale
    if attn_mask is not None:
        attn = attn + attn_mask
    attn = attn.softmax(dim=-1)
    attn = self.attn_drop(attn)
    self.attn_map = attn
    x = (attn @ v).transpose(1, 2).reshape(B, N, C)
    x = self.proj(x)
    x = self.proj_drop(x)
    return x


class DINOFeatureExtractor(nn.Module):
    def __init__(self,
                 hf_path: str = DEFAULT_CONFIG["dino_hf_path"],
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
        # CLS + register tokens (e.g. 5 for *_reg4_dinov2). Patch tokens start after them,
        # both in the token sequence and in the attention maps.
        self.num_prefix_tokens = int(getattr(self.pretrained_model, "num_prefix_tokens", 1))
        self.start_index = self.num_prefix_tokens

        n_blocks = len(self.pretrained_model.blocks)
        bad = [i for i in set(self.feature_layer_indices + self.reg_layer_indices) if not 1 <= i <= n_blocks]
        if bad:
            raise ValueError(f"Layer indices {bad} out of range 1..{n_blocks} for {hf_path}")
        for i in self.reg_layer_indices:
            attn = self.pretrained_model.blocks[i - 1].attn
            attn.store_attn = False
            attn.forward = types.MethodType(_attn_forward_with_map, attn)

    def forward(self, x: torch.Tensor, use_reg: bool = False):
        x = (x - self.mu) / self.std
        x = self.pretrained_model.patch_embed(x)
        x = self.pretrained_model._pos_embed(x)
        x = self.pretrained_model.patch_drop(x)
        x = self.pretrained_model.norm_pre(x)

        out = []
        attention_weights = []
        p = self.start_index

        for idx, layer in enumerate(self.pretrained_model.blocks, start=1):
            cache = use_reg and idx in self.reg_layer_indices
            if idx in self.reg_layer_indices:
                layer.attn.store_attn = cache
            x = layer(x)
            if idx in self.feature_layer_indices:
                features_layer = self.pretrained_model.norm(x[:, p:, :])
                out.append(features_layer)

            if cache:
                attention_weights.append(layer.attn.attn_map[:, :, p:, p:])  # drop CLS / register rows and columns
                layer.attn.attn_map = None
                layer.attn.store_attn = False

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

    freeze:
      none     : train every backbone parameter (PatchGuard's recipe; it trains from scratch)
      embed    : freeze patch + positional embeddings, only when `pretrained` (previous default)
      backbone : freeze the whole ViT; only the discriminator and image head train
    """
    def __init__(self,
                 hf_path: str = DEFAULT_CONFIG["dino_hf_path"],
                 image_size: int = DEFAULT_CONFIG["image_size"],
                 hidden_dim: int = 2048,
                 dsc_layers: int = 1,
                 dsc_heads: int = 4,
                 mode: str = DEFAULT_CONFIG["mode"],
                 pretrained: bool = DEFAULT_CONFIG["pretrained"],
                 freeze: str = DEFAULT_CONFIG["dino_freeze"],
                 device: str = DEFAULT_CONFIG["device"]):
        super().__init__()
        if freeze not in FREEZE_CHOICES:
            raise ValueError(f"freeze must be one of {FREEZE_CHOICES}, got '{freeze}'")
        self.mode = mode
        self.device = device
        self.hf_path = hf_path
        self.freeze = freeze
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

        vit = self.feature_extractor.pretrained_model
        if freeze == "backbone":
            for param in vit.parameters():
                param.requires_grad = False
        elif freeze == "embed" and pretrained:
            for param in vit.patch_embed.parameters():
                param.requires_grad = False
            if getattr(vit, "pos_embed", None) is not None:
                vit.pos_embed.requires_grad = False

    @property
    def supports_attention_reg(self) -> bool:
        """The attention regularizer needs trainable backbone attention; False for freeze='backbone'."""
        return any(p.requires_grad for p in self.feature_extractor.pretrained_model.blocks.parameters())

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
        forward(x, use_reg=True). The cache is consumed: call once per regularized forward,
        before any other forward pass.

        A = softmax attention over patch tokens only (CLS/register rows and columns removed,
        so rows sum to <= 1), U = 1/N, N = number of patches.

        kl_uniform     : PatchGuard public code (rohban-lab/PatchGuard loss.py, reg_type="KL_divergence"):
                         sum_l c_l * F.kl_div(log A_l, U, reduction='mean'), c = (0.005, 0.01, 0.05).
                         F.kl_div(log A, U) is KL(U || A). 'mean' averages over all B*H*N*N entries,
                         i.e. it equals the per-row KL divided by N (tiny: ~1e-4 in practice).
        kl_uniform_row : same KL(U || A) and coefficients, averaged over attention rows
                         (the per-row KL, N times kl_uniform).
        relu_uniform   : (1/L) sum_l N * mean ReLU(1/N - A_l) (previous implementation in this repo).
        inv_mass       : PatchGuard paper Eq. 4: 1 / sum A * 1(A <= delta), averaged over the batch.
        """
        weights = getattr(self, "last_attn_weights", None)
        if not weights:
            raise RuntimeError("No cached attention maps: call forward(x, use_reg=True) immediately before.")
        self.last_attn_weights = None  # consume: release the maps once the loss references them
        n = weights[0].shape[-1]
        delta = delta if delta is not None else 1.0 / n
        reg = 0.0
        for i, w in enumerate(weights):
            w = w.float()  # [B, H, N, N]
            coef = self.KL_UNIFORM_COEFS[min(i, len(self.KL_UNIFORM_COEFS) - 1)]
            if reg_type == "kl_uniform":
                reg = reg + coef * F.kl_div(torch.log(w + 1e-8), torch.full_like(w, 1.0 / n), reduction="mean")
            elif reg_type == "kl_uniform_row":
                kl_rows = ((1.0 / n) * (math.log(1.0 / n) - torch.log(w + 1e-8))).sum(-1)  # [B, H, N]
                reg = reg + coef * kl_rows.mean()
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
                     device: str = DEFAULT_CONFIG["device"],
                     hf_path: str = DEFAULT_CONFIG["dino_hf_path"],
                     freeze: str = DEFAULT_CONFIG["dino_freeze"]) -> DINOPatchGuard:
    """Builds and returns the DINOv2 baseline model."""
    model = DINOPatchGuard(
        hf_path=hf_path,
        image_size=image_size,
        mode=mode,
        pretrained=pretrained,
        freeze=freeze,
        device=device
    )
    return model.to(device)
