"""
Diffusion Model Architecture: Score-Based Denoising U-Net
=========================================================
Implements a self-contained Gaussian Diffusion U-Net for nominal industrial
sample generation at 224x224 (and 128x128 / 256x256), with sinusoidal timestep
embeddings, multi-scale residual blocks, spatial self-attention, and skip connections.
Matches the EDM / DDPM continuous score-based generative paradigm from DM-Improves-AT.
"""

import math
from typing import Tuple, List, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


def get_timestep_embedding(timesteps: torch.Tensor, embedding_dim: int) -> torch.Tensor:
    """
    Build sinusoidal embeddings for diffusion timesteps (Vaswani et al. / Ho et al.).
    Args:
        timesteps: [B] 1D tensor of timesteps.
        embedding_dim: Embedding dimension (e.g., 256).
    Returns:
        [B, embedding_dim] sinusoidal position embeddings.
    """
    assert len(timesteps.shape) == 1, "timesteps must be 1D"
    half_dim = embedding_dim // 2
    emb = math.log(10000.0) / (half_dim - 1)
    emb = torch.exp(torch.arange(half_dim, dtype=torch.float32, device=timesteps.device) * -emb)
    emb = timesteps.float()[:, None] * emb[None, :]
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)
    if embedding_dim % 2 == 1:  # Zero-pad if odd
        emb = F.pad(emb, (0, 1))
    return emb


def get_group_norm(channels: int, max_groups: int = 32) -> nn.GroupNorm:
    """Finds the largest valid divisor <= max_groups to ensure channels % num_groups == 0."""
    for g in [32, 16, 8, 4, 2, 1]:
        if g <= max_groups and channels % g == 0:
            return nn.GroupNorm(num_groups=g, num_channels=channels, eps=1e-6)
    return nn.GroupNorm(num_groups=1, num_channels=channels, eps=1e-6)


class SpatialSelfAttention(nn.Module):
    """
    Multi-Head Spatial Self-Attention for diffusion feature maps.
    Applied at intermediate and bottleneck resolutions (e.g. 14x14, 28x28).
    """
    def __init__(self, channels: int, num_heads: int = 4):
        super().__init__()
        self.channels = channels
        for h in [num_heads, 4, 2, 1]:
            if channels % h == 0:
                self.num_heads = h
                break
        self.head_dim = channels // self.num_heads

        self.norm = get_group_norm(channels)
        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1, bias=True)
        self.proj = nn.Conv2d(channels, channels, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        h_norm = self.norm(x)
        qkv = self.qkv(h_norm)  # [B, 3*C, H, W]
        q, k, v = torch.chunk(qkv, 3, dim=1)

        # Reshape to [B, num_heads, H*W, head_dim]
        q = q.view(b, self.num_heads, self.head_dim, h * w).transpose(2, 3)
        k = k.view(b, self.num_heads, self.head_dim, h * w).transpose(2, 3)
        v = v.view(b, self.num_heads, self.head_dim, h * w).transpose(2, 3)

        # Memory-efficient scaled dot-product attention (FlashAttention kernel)
        out = F.scaled_dot_product_attention(q, k, v)

        out = out.transpose(2, 3).contiguous().view(b, c, h, w)
        return x + self.proj(out)


class ResnetBlock(nn.Module):
    """
    Residual Block with time-embedding conditioning and GroupNorm.
    """
    def __init__(self, in_channels: int, out_channels: int, time_emb_dim: int, dropout: float = 0.0):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        self.norm1 = get_group_norm(in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)

        self.time_proj = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_emb_dim, out_channels)
        )

        self.norm2 = get_group_norm(out_channels)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)

        if in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor, time_emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        # Project and add time embedding
        time_term = self.time_proj(time_emb)[:, :, None, None]
        h = h + time_term
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
        return h + self.shortcut(x)


class Downsample(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2.0, mode="nearest")
        return self.conv(x)


class DiffusionUNet(nn.Module):
    """
    Diffusion Denoising U-Net Architecture.
    Predicts added Gaussian noise eps_theta(x_t, t) for sample synthesis.
    """
    def __init__(self,
                 in_channels: int = 3,
                 out_channels: int = 3,
                 base_channels: int = 64,
                 channel_mult: Tuple[int, ...] = (1, 2, 4, 4),
                 attention_resolutions: Tuple[int, ...] = (14, 28),
                 num_res_blocks: int = 2,
                 time_emb_dim: int = 256,
                 dropout: float = 0.0):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.base_channels = base_channels
        self.channel_mult = channel_mult
        self.attention_resolutions = attention_resolutions
        self.num_res_blocks = num_res_blocks
        self.time_emb_dim = time_emb_dim

        # 1. Timestep Embedding MLP
        self.time_mlp = nn.Sequential(
            nn.Linear(time_emb_dim, time_emb_dim * 2),
            nn.SiLU(),
            nn.Linear(time_emb_dim * 2, time_emb_dim)
        )

        # 2. Initial Convolution
        self.conv_in = nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1)

        # 3. Downsampling Path
        self.down_blocks = nn.ModuleList()
        current_channels = base_channels
        in_channels_list = [current_channels]

        for level, mult in enumerate(channel_mult):
            level_out_channels = base_channels * mult
            for _ in range(num_res_blocks):
                res_block = ResnetBlock(current_channels, level_out_channels, time_emb_dim, dropout=dropout)
                current_channels = level_out_channels
                attn = SpatialSelfAttention(current_channels) if (level in [2, 3]) else nn.Identity()
                self.down_blocks.append(nn.ModuleList([res_block, attn]))
                in_channels_list.append(current_channels)

            if level != len(channel_mult) - 1:
                self.down_blocks.append(Downsample(current_channels))
                in_channels_list.append(current_channels)

        # 4. Bottleneck / Mid Blocks
        self.mid_block1 = ResnetBlock(current_channels, current_channels, time_emb_dim, dropout=dropout)
        self.mid_attn = SpatialSelfAttention(current_channels)
        self.mid_block2 = ResnetBlock(current_channels, current_channels, time_emb_dim, dropout=dropout)

        # 5. Upsampling Path
        self.up_blocks = nn.ModuleList()
        for level, mult in reversed(list(enumerate(channel_mult))):
            level_out_channels = base_channels * mult
            for _ in range(num_res_blocks + 1):
                skip_channels = in_channels_list.pop()
                res_block = ResnetBlock(current_channels + skip_channels, level_out_channels, time_emb_dim, dropout=dropout)
                current_channels = level_out_channels
                attn = SpatialSelfAttention(current_channels) if (level in [2, 3]) else nn.Identity()
                self.up_blocks.append(nn.ModuleList([res_block, attn]))

            if level != 0:
                self.up_blocks.append(Upsample(current_channels))

        # 6. Output Projection
        self.norm_out = get_group_norm(current_channels)
        self.conv_out = nn.Conv2d(current_channels, out_channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        """
        Forward pass predicting noise epsilon.
        Args:
            x: [B, C, H, W] noisy input image batch.
            timesteps: [B] discrete timesteps in [0, T-1].
        Returns:
            [B, C, H, W] predicted noise tensor.
        """
        t_emb = get_timestep_embedding(timesteps, self.time_emb_dim)
        t_emb = self.time_mlp(t_emb)

        h = self.conv_in(x)
        hs = [h]

        # Downsampling
        for block in self.down_blocks:
            if isinstance(block, Downsample):
                h = block(h)
                hs.append(h)
            else:
                res_block, attn = block
                h = res_block(h, t_emb)
                h = attn(h)
                hs.append(h)

        # Middle
        h = self.mid_block1(h, t_emb)
        h = self.mid_attn(h)
        h = self.mid_block2(h, t_emb)

        # Upsampling
        for block in self.up_blocks:
            if isinstance(block, Upsample):
                h = block(h)
            else:
                res_block, attn = block
                skip = hs.pop()
                h = torch.cat([h, skip], dim=1)
                h = res_block(h, t_emb)
                h = attn(h)

        h = F.silu(self.norm_out(h))
        return self.conv_out(h)


def build_diffusion_unet(in_channels: int = 3,
                         out_channels: int = 3,
                         base_channels: int = 64,
                         channel_mult: Tuple[int, ...] = (1, 2, 4, 4),
                         time_emb_dim: int = 256,
                         device: str = "cpu") -> DiffusionUNet:
    """Convenience factory for instantiating the DiffusionUNet model."""
    model = DiffusionUNet(
        in_channels=in_channels,
        out_channels=out_channels,
        base_channels=base_channels,
        channel_mult=channel_mult,
        time_emb_dim=time_emb_dim
    )
    return model.to(device)
