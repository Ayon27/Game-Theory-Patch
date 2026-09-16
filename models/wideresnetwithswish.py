"""
Diffusion Model Architecture: WideResNet with Swish Activations
==============================================================
WideResNet-28-10 with Swish (SiLU) non-linearities, representing the
diffusion-trained / diffusion-augmented robust backbone.

Supports:
1. Image-level binary classification (2 logits: Normal vs Anomaly).
2. Patch-level spatial anomaly scoring (grid of patch scores).
3. Simultaneous multi-task output ('both').
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

_ACTIVATION = {
    "relu": nn.ReLU,
    "swish": nn.SiLU,
}


class _Block(nn.Module):
    def __init__(
        self, in_planes: int, out_planes: int, stride: int, activation_fn=nn.SiLU
    ):
        super().__init__()
        self.batchnorm_0 = nn.BatchNorm2d(in_planes, momentum=0.01)
        self.act_0 = activation_fn(inplace=True)
        self.conv_0 = nn.Conv2d(
            in_planes,
            out_planes,
            kernel_size=3,
            stride=stride,
            padding=1 if stride == 2 else 0,
            bias=False,
        )
        self.batchnorm_1 = nn.BatchNorm2d(out_planes, momentum=0.01)
        self.act_1 = activation_fn(inplace=True)
        self.conv_1 = nn.Conv2d(
            out_planes, out_planes, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.has_shortcut = in_planes != out_planes
        if self.has_shortcut:
            self.shortcut = nn.Conv2d(
                in_planes,
                out_planes,
                kernel_size=1,
                stride=stride,
                padding=0,
                bias=False,
            )
        else:
            self.shortcut = None
        self._stride = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.has_shortcut:
            x = self.act_0(self.batchnorm_0(x))
        else:
            out = self.act_0(self.batchnorm_0(x))
        v = x if self.has_shortcut else out

        if self._stride == 1:
            v = F.pad(v, (1, 1, 1, 1))

        out = self.conv_0(v)
        out = self.act_1(self.batchnorm_1(out))
        out = self.conv_1(out)
        out = out + (self.shortcut(x) if self.has_shortcut else x)
        return out


class _BlockGroup(nn.Module):
    def __init__(
        self,
        num_blocks: int,
        in_planes: int,
        out_planes: int,
        stride: int,
        activation_fn=nn.SiLU,
    ):
        super().__init__()
        blocks = []
        for i in range(num_blocks):
            blocks.append(
                _Block(
                    in_planes if i == 0 else out_planes,
                    out_planes,
                    stride if i == 0 else 1,
                    activation_fn=activation_fn,
                )
            )
        self.block = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class WideResNetSwish(nn.Module):
    """
    Diffusion Model Backbone: WideResNet with Swish/SiLU.
    Capable of dual-head inference:
      - Image-level classification (logits for Normal vs Anomaly)
      - Patch-level spatial anomaly scoring (e.g. 16x16 = 256 patches)
    """

    def __init__(
        self,
        num_classes: int = 2,
        depth: int = 28,
        width: int = 10,
        activation_fn=nn.SiLU,
        num_input_channels: int = 3,
        patches_per_side: int = 16,
        mode: str = "both",
        gradient_checkpointing: bool = True,
    ):
        super().__init__()
        self.mode = mode
        self.patches_per_side = patches_per_side
        self.num_patches = patches_per_side * patches_per_side
        self.num_classes = num_classes
        self.gradient_checkpointing = gradient_checkpointing

        num_channels = [16, 16 * width, 32 * width, 64 * width]
        assert (depth - 4) % 6 == 0, f"depth {depth} must satisfy (depth - 4) % 6 == 0"
        num_blocks = (depth - 4) // 6

        self.init_conv = nn.Conv2d(
            num_input_channels,
            num_channels[0],
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.layer = nn.Sequential(
            _BlockGroup(
                num_blocks,
                num_channels[0],
                num_channels[1],
                1,
                activation_fn=activation_fn,
            ),
            _BlockGroup(
                num_blocks,
                num_channels[1],
                num_channels[2],
                2,
                activation_fn=activation_fn,
            ),
            _BlockGroup(
                num_blocks,
                num_channels[2],
                num_channels[3],
                2,
                activation_fn=activation_fn,
            ),
        )
        self.batchnorm = nn.BatchNorm2d(num_channels[3], momentum=0.01)
        self.act = activation_fn(inplace=True)
        self.num_channels = num_channels[3]

        # 1. Image-level classification head
        self.logits = nn.Linear(num_channels[3], num_classes)

        # 2. Patch-level spatial anomaly scoring head
        self.patch_head = nn.Sequential(
            nn.Conv2d(num_channels[3], 64, kernel_size=1),
            activation_fn(),
            nn.Conv2d(64, 1, kernel_size=1),
        )

        # Weight Initialization
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2.0 / n))
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()
            elif isinstance(m, nn.Linear):
                m.bias.data.zero_()

    def set_mode(self, mode: str):
        assert mode in ["image", "patch", "both"], f"Unknown mode: {mode}"
        self.mode = mode

    def forward(self, x: torch.Tensor):
        out = self.init_conv(x)
        if self.training and self.gradient_checkpointing:
            for group in self.layer:
                for blk in group.block:
                    out = checkpoint(blk, out, use_reentrant=False)
        else:
            out = self.layer(out)
        features = self.act(self.batchnorm(out))  # [B, C, H', W']

        # Image-level head
        pooled = F.adaptive_avg_pool2d(features, 1).view(features.size(0), -1)
        logits = self.logits(pooled)

        # Patch-level head
        patch_features = F.adaptive_avg_pool2d(
            features, (self.patches_per_side, self.patches_per_side)
        )
        patch_scores = self.patch_head(patch_features).view(
            features.size(0), self.num_patches
        )

        if self.mode == "image":
            return logits
        elif self.mode == "patch":
            return patch_scores
        else:
            return logits, patch_scores


def build_diffusion_model(
    num_classes: int = 2,
    depth: int = 28,
    width: int = 10,
    patches_per_side: int = 16,
    mode: str = "both",
    gradient_checkpointing: bool = True,
    device: str = "cpu",
) -> WideResNetSwish:
    """Builds and returns the Diffusion WRN-28-10-Swish model."""
    model = WideResNetSwish(
        num_classes=num_classes,
        depth=depth,
        width=width,
        activation_fn=nn.SiLU,
        num_input_channels=3,
        patches_per_side=patches_per_side,
        mode=mode,
        gradient_checkpointing=gradient_checkpointing,
    )
    return model.to(device)
