"""
WideResNet-28-10 Backbone for Adversarial Anomaly Detection
============================================================
Unified architecture supporting both Swish (SiLU) and ReLU activations.
Used as the backbone for WRN and RAMP defense experts.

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

from configs.default_config import DEFAULT_CONFIG


class _Block(nn.Module):
    def __init__(self, in_planes: int, out_planes: int, stride: int, activation_fn=nn.SiLU):
        super().__init__()
        self.batchnorm_0 = nn.BatchNorm2d(in_planes, momentum=0.01)
        self.act_0 = activation_fn(inplace=True)
        self.conv_0 = nn.Conv2d(
            in_planes, out_planes, kernel_size=3, stride=stride,
            padding=1 if stride == 2 else 0, bias=False,
        )
        self.batchnorm_1 = nn.BatchNorm2d(out_planes, momentum=0.01)
        self.act_1 = activation_fn(inplace=True)
        self.conv_1 = nn.Conv2d(out_planes, out_planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.has_shortcut = in_planes != out_planes
        if self.has_shortcut:
            self.shortcut = nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, padding=0, bias=False)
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
    def __init__(self, num_blocks: int, in_planes: int, out_planes: int, stride: int, activation_fn=nn.SiLU):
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


class WideResNet(nn.Module):
    """
    Unified WideResNet backbone supporting both Swish (SiLU) and ReLU activations.
    Dual-head inference:
      - Image-level classification (logits for Normal vs Anomaly)
      - Patch-level spatial anomaly scoring (e.g. 16x16 = 256 patches)
    """

    def __init__(
        self,
        num_classes: int = DEFAULT_CONFIG["num_classes"],
        depth: int = 28,
        width: int = 10,
        activation_fn=nn.SiLU,
        num_input_channels: int = 3,
        patches_per_side: int = DEFAULT_CONFIG["image_size"] // DEFAULT_CONFIG["patch_size"],
        mode: str = DEFAULT_CONFIG["mode"],
        gradient_checkpointing: bool = DEFAULT_CONFIG["gradient_checkpointing"],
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
            num_input_channels, num_channels[0],
            kernel_size=3, stride=1, padding=1, bias=False,
        )
        self.layer = nn.Sequential(
            _BlockGroup(num_blocks, num_channels[0], num_channels[1], 1, activation_fn=activation_fn),
            _BlockGroup(num_blocks, num_channels[1], num_channels[2], 2, activation_fn=activation_fn),
            _BlockGroup(num_blocks, num_channels[2], num_channels[3], 2, activation_fn=activation_fn),
        )
        self.batchnorm = nn.BatchNorm2d(num_channels[3], momentum=0.01)
        self.act = activation_fn(inplace=True)
        self.num_channels = num_channels[3]

        # Image-level classification head
        self.logits = nn.Linear(num_channels[3], num_classes)

        # Patch-level spatial anomaly scoring head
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
        features = self.act(self.batchnorm(out))

        # Image-level head
        pooled = F.adaptive_avg_pool2d(features, 1).view(features.size(0), -1)
        logits = self.logits(pooled)

        # Patch-level head
        patch_features = F.adaptive_avg_pool2d(features, (self.patches_per_side, self.patches_per_side))
        patch_scores = self.patch_head(patch_features).view(features.size(0), self.num_patches)

        if self.mode == "image":
            return logits
        elif self.mode == "patch":
            return patch_scores
        else:
            return logits, patch_scores


class PretrainedWideResNet(nn.Module):
    """
    ImageNet-Pretrained WideResNet-50-2 Backbone for Anomaly Detection.
    Uses torchvision's official wide_resnet50_2 weights (Wide_ResNet50_2_Weights.DEFAULT).
    
    Provides:
    1. Rich pretrained ImageNet visual representations.
    2. Image-level binary classification logits (2 logits: normal vs anomaly).
    3. Patch-level spatial anomaly scoring (grid of patch scores, e.g. 16x16 = 256 patches).
    4. Gradient checkpointing support for configurable VRAM footprints.
    5. Fully differentiable forward pass for PGD / TRADES adversarial attacks.
    """
    def __init__(self,
                 num_classes: int = DEFAULT_CONFIG["num_classes"],
                 patches_per_side: int = DEFAULT_CONFIG["image_size"] // DEFAULT_CONFIG["patch_size"],
                 mode: str = DEFAULT_CONFIG["mode"],
                 pretrained: bool = DEFAULT_CONFIG["pretrained"],
                 gradient_checkpointing: bool = DEFAULT_CONFIG["gradient_checkpointing"]):
        super().__init__()
        self.num_classes = num_classes
        self.patches_per_side = patches_per_side
        self.num_patches = patches_per_side * patches_per_side
        self.mode = mode
        self.gradient_checkpointing = gradient_checkpointing

        import torchvision.models as tv_models
        weights = tv_models.Wide_ResNet50_2_Weights.DEFAULT if pretrained else None
        base = tv_models.wide_resnet50_2(weights=weights)

        self.conv1 = base.conv1
        self.bn1 = base.bn1
        self.relu = base.relu
        self.maxpool = base.maxpool
        self.layer1 = base.layer1
        self.layer2 = base.layer2
        self.layer3 = base.layer3
        self.layer4 = base.layer4

        feature_dim = 2048  # wide_resnet50_2 final block feature dimension
        layer2_dim = 512    # wide_resnet50_2 layer2 feature dimension (28x28)

        # Image-level anomaly head
        self.logits = nn.Linear(feature_dim, num_classes)

        # Patch-level anomaly head branched from layer2 for high spatial resolution
        self.patch_head = nn.Conv2d(layer2_dim, 1, kernel_size=1, bias=True)

        self.pretrained = pretrained

        # Freeze early backbone parameters if pretrained, while allowing layer4 to adapt to defect features
        if pretrained:
            for m in [self.conv1, self.bn1, self.layer1, self.layer2, self.layer3]:
                for param in m.parameters():
                    param.requires_grad = False
                m.eval()
            for param in self.layer4.parameters():
                param.requires_grad = True

        self._init_heads()

    def _init_heads(self):
        nn.init.kaiming_normal_(self.logits.weight, mode='fan_in', nonlinearity='linear')
        nn.init.zeros_(self.logits.bias)
        nn.init.kaiming_normal_(self.patch_head.weight, mode='fan_in', nonlinearity='linear')
        nn.init.zeros_(self.patch_head.bias)

    def train(self, mode: bool = True):
        super().train(mode)
        if getattr(self, "pretrained", False) and mode:
            for m in [self.conv1, self.bn1, self.layer1, self.layer2, self.layer3]:
                m.eval()

    def set_mode(self, mode: str):
        assert mode in ["image", "patch", "both"], f"Unknown mode: {mode}"
        self.mode = mode

    def forward(self, x: torch.Tensor):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        if self.training and self.gradient_checkpointing:
            x = checkpoint(self.layer1, x, use_reentrant=False)
            l2_out = checkpoint(self.layer2, x, use_reentrant=False)
            x = checkpoint(self.layer3, l2_out, use_reentrant=False)
            features = checkpoint(self.layer4, x, use_reentrant=False)
        else:
            x = self.layer1(x)
            l2_out = self.layer2(x)
            x = self.layer3(l2_out)
            features = self.layer4(x)

        # Image-level head (from layer4, 7x7)
        pooled = F.adaptive_avg_pool2d(features, 1).view(features.size(0), -1)
        logits = self.logits(pooled)

        # Patch-level head (from layer2, 28x28): safely pool down to 16x16
        patch_features = F.adaptive_avg_pool2d(l2_out, (self.patches_per_side, self.patches_per_side))
        patch_scores = self.patch_head(patch_features).view(features.size(0), self.num_patches)

        if self.mode == "image":
            return logits
        elif self.mode == "patch":
            return patch_scores
        else:
            return logits, patch_scores


def _load_checkpoint_if_provided(model: nn.Module, pretrained_path: str = None):
    import os
    if pretrained_path and os.path.exists(pretrained_path):
        data = torch.load(pretrained_path, map_location="cpu")
        sd = data.get("state_dict", data.get("model_state_dict", data))
        clean_sd = {k.replace("module.", "").replace("model.", ""): v for k, v in sd.items()}
        model.load_state_dict(clean_sd, strict=False)
        print(f"Loaded pretrained weights from {pretrained_path}")


def build_wrn_model(
    num_classes: int = DEFAULT_CONFIG["num_classes"],
    depth: int = 28,
    width: int = 10,
    patches_per_side: int = DEFAULT_CONFIG["image_size"] // DEFAULT_CONFIG["patch_size"],
    mode: str = DEFAULT_CONFIG["mode"],
    gradient_checkpointing: bool = DEFAULT_CONFIG["gradient_checkpointing"],
    device: str = DEFAULT_CONFIG["device"],
    pretrained: bool = DEFAULT_CONFIG["pretrained"],
    pretrained_path: str = DEFAULT_CONFIG["pretrained_path"],
) -> nn.Module:
    """
    Builds and returns the WideResNet model.
    When pretrained=True and pretrained_path is None, instantiates ImageNet-pretrained WideResNet-50-2.
    When pretrained=False, constructs WideResNet-28-10-Swish from scratch.
    If pretrained_path is provided, loads weights from that path.
    """
    if pretrained and pretrained_path is None:
        model = PretrainedWideResNet(
            num_classes=num_classes,
            patches_per_side=patches_per_side,
            mode=mode,
            pretrained=True,
            gradient_checkpointing=gradient_checkpointing
        )
    else:
        model = WideResNet(
            num_classes=num_classes, depth=depth, width=width,
            activation_fn=nn.SiLU, num_input_channels=3,
            patches_per_side=patches_per_side, mode=mode,
            gradient_checkpointing=gradient_checkpointing,
        )
        if pretrained_path is not None:
            _load_checkpoint_if_provided(model, pretrained_path)

    return model.to(device)


def build_ramp_model(
    num_classes: int = DEFAULT_CONFIG["num_classes"],
    depth: int = 28,
    width: int = 10,
    patches_per_side: int = DEFAULT_CONFIG["image_size"] // DEFAULT_CONFIG["patch_size"],
    mode: str = DEFAULT_CONFIG["mode"],
    gradient_checkpointing: bool = DEFAULT_CONFIG["gradient_checkpointing"],
    device: str = DEFAULT_CONFIG["device"],
    pretrained: bool = DEFAULT_CONFIG["pretrained"],
    pretrained_path: str = DEFAULT_CONFIG["pretrained_path"],
) -> nn.Module:
    """
    Builds and returns the RAMP WideResNet model.
    When pretrained=True and pretrained_path is None, instantiates ImageNet-pretrained WideResNet-50-2.
    When pretrained=False, constructs WideResNet-28-10-ReLU from scratch.
    If pretrained_path is provided, loads weights from that path.
    """
    if pretrained and pretrained_path is None:
        model = PretrainedWideResNet(
            num_classes=num_classes,
            patches_per_side=patches_per_side,
            mode=mode,
            pretrained=True,
            gradient_checkpointing=gradient_checkpointing
        )
    else:
        model = WideResNet(
            num_classes=num_classes, depth=depth, width=width,
            activation_fn=nn.ReLU, num_input_channels=3,
            patches_per_side=patches_per_side, mode=mode,
            gradient_checkpointing=gradient_checkpointing,
        )
        if pretrained_path is not None:
            _load_checkpoint_if_provided(model, pretrained_path)

    return model.to(device)


