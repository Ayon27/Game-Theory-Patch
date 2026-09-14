"""
RAMP Model Architecture: WideResNet with ReLU Ramp
==================================================
WideResNet model architecture with ReLU / Ramp activations, configured
for adversarial robustness and ready to be loaded or trained as the second
defense expert in the game-theoretic pool.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicBlock(nn.Module):
    def __init__(self, in_planes: int, out_planes: int, stride: int, dropRate: float = 0.0, activation_fn=nn.ReLU):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_planes)
        self.relu1 = activation_fn(inplace=True)
        self.conv1 = nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_planes)
        self.relu2 = activation_fn(inplace=True)
        self.conv2 = nn.Conv2d(out_planes, out_planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.droprate = dropRate
        self.equalInOut = (in_planes == out_planes)
        self.convShortcut = (
            None if self.equalInOut else
            nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, padding=0, bias=False)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.equalInOut:
            x = self.relu1(self.bn1(x))
            out = x
        else:
            out = self.relu1(self.bn1(x))

        out = self.conv1(out)
        out = self.relu2(self.bn2(out))

        if self.droprate > 0:
            out = F.dropout(out, p=self.droprate, training=self.training)

        out = self.conv2(out)
        shortcut = x if self.equalInOut else self.convShortcut(x)
        return torch.add(shortcut, out)


class NetworkBlock(nn.Module):
    def __init__(self, nb_layers: int, in_planes: int, out_planes: int, block, stride: int, dropRate: float = 0.0, activation_fn=nn.ReLU):
        super().__init__()
        layers = []
        for i in range(int(nb_layers)):
            layers.append(
                block(
                    in_planes if i == 0 else out_planes,
                    out_planes,
                    stride if i == 0 else 1,
                    dropRate,
                    activation_fn=activation_fn
                )
            )
        self.layer = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, use_checkpoint: bool = False) -> torch.Tensor:
        if use_checkpoint:
            from torch.utils.checkpoint import checkpoint
            for blk in self.layer:
                x = checkpoint(blk, x, use_reentrant=False)
            return x
        return self.layer(x)


class WideResNetRAMP(nn.Module):
    """
    RAMP Model Backbone: WideResNet architecture.
    Supports both Image-level classification and Patch-level anomaly scoring.
    """
    def __init__(self,
                 depth: int = 28,
                 num_classes: int = 2,
                 widen_factor: int = 10,
                 dropRate: float = 0.0,
                 num_input_channels: int = 3,
                 patches_per_side: int = 16,
                 mode: str = "both",
                 activation_fn = nn.ReLU,
                 gradient_checkpointing: bool = True):
        super().__init__()
        self.mode = mode
        self.patches_per_side = patches_per_side
        self.num_patches = patches_per_side * patches_per_side
        self.num_classes = num_classes
        self.gradient_checkpointing = gradient_checkpointing

        nChannels = [16, 16 * widen_factor, 32 * widen_factor, 64 * widen_factor]
        assert ((depth - 4) % 6 == 0)
        n = (depth - 4) // 6

        self.conv1 = nn.Conv2d(num_input_channels, nChannels[0], kernel_size=3, stride=1, padding=1, bias=False)
        self.block1 = NetworkBlock(n, nChannels[0], nChannels[1], BasicBlock, 1, dropRate, activation_fn)
        self.block2 = NetworkBlock(n, nChannels[1], nChannels[2], BasicBlock, 2, dropRate, activation_fn)
        self.block3 = NetworkBlock(n, nChannels[2], nChannels[3], BasicBlock, 2, dropRate, activation_fn)

        self.bn1 = nn.BatchNorm2d(nChannels[3])
        self.relu = activation_fn(inplace=True)
        self.nChannels = nChannels[3]

        # 1. Image-level classification head
        self.fc = nn.Linear(nChannels[3], num_classes)

        # 2. Patch-level anomaly scoring head
        self.patch_head = nn.Sequential(
            nn.Conv2d(nChannels[3], 64, kernel_size=1),
            activation_fn(),
            nn.Conv2d(64, 1, kernel_size=1)
        )

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                k = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / k))
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()
            elif isinstance(m, nn.Linear):
                m.bias.data.zero_()

    def set_mode(self, mode: str):
        assert mode in ["image", "patch", "both"], f"Unknown mode: {mode}"
        self.mode = mode

    def forward(self, x: torch.Tensor):
        use_ckpt = self.training and self.gradient_checkpointing
        out = self.conv1(x)
        out = self.block1(out, use_checkpoint=use_ckpt)
        out = self.block2(out, use_checkpoint=use_ckpt)
        out = self.block3(out, use_checkpoint=use_ckpt)
        features = self.relu(self.bn1(out))

        # Image-level head
        pooled = F.adaptive_avg_pool2d(features, 1).view(features.size(0), self.nChannels)
        logits = self.fc(pooled)

        # Patch-level head
        patch_features = F.adaptive_avg_pool2d(features, (self.patches_per_side, self.patches_per_side))
        patch_scores = self.patch_head(patch_features).view(features.size(0), self.num_patches)

        if self.mode == "image":
            return logits
        elif self.mode == "patch":
            return patch_scores
        else:
            return logits, patch_scores


def build_ramp_model(num_classes: int = 2,
                     depth: int = 28,
                     width: int = 10,
                     patches_per_side: int = 16,
                     mode: str = "both",
                     gradient_checkpointing: bool = True,
                     device: str = "cpu") -> WideResNetRAMP:
    """Builds and returns the RAMP model."""
    model = WideResNetRAMP(
        depth=depth,
        num_classes=num_classes,
        widen_factor=width,
        num_input_channels=3,
        patches_per_side=patches_per_side,
        mode=mode,
        activation_fn=nn.ReLU,
        gradient_checkpointing=gradient_checkpointing
    )
    return model.to(device)
