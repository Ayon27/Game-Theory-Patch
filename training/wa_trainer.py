"""
Model Weight Averaging (WA / EMA) Engine
========================================
Implements Polyak/EMA Weight Averaging and BatchNorm calibration
as used in DM-Improves-AT (Wang et al., 2023; Gowal et al., 2020).
"""

import copy
import torch
import torch.nn as nn
from typing import List, Dict, Optional

from configs.default_config import DEFAULT_CONFIG


class WeightAveraging:
    """
    Maintains an exponential moving average (EMA) shadow model.
    """
    def __init__(self, model: nn.Module, tau: float = DEFAULT_CONFIG["tau"], warmup_steps: int = 100):
        self.source_model = model
        self.tau = tau
        self.warmup_steps = warmup_steps
        self.wa_model = copy.deepcopy(model)
        for p in self.wa_model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: Optional[nn.Module] = None, step: int = 0):
        """
        Updates WA parameters with dynamic warmup decay transitioning to tau.
        """
        if model is None:
            model = self.source_model
        # Dynamic warmup decay rate as in DM-Improves-AT
        if step < self.warmup_steps:
            decay = min(self.tau, (1.0 + step) / (10.0 + step))
        else:
            decay = self.tau

        for p_wa, p_model in zip(self.wa_model.parameters(), model.parameters()):
            p_wa.data.mul_(decay).add_(p_model.data, alpha=1.0 - decay)

    @torch.no_grad()
    def update_bn(self, loader, device: str = DEFAULT_CONFIG["device"], max_batches: int = 200):
        """
        Calibrates BatchNorm running mean and variance of the WA model
        by passing training samples through in train mode without gradients.
        For pretrained backbones, only recalibrates BN in trainable layers (e.g. layer4),
        preserving frozen early-layer population statistics.
        """
        self.wa_model.train()  # PretrainedWideResNet.train() keeps frozen layers in eval

        # Only reset BN layers that have trainable parameters
        momentums = {}
        for m in self.wa_model.modules():
            if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                # Skip BN layers whose weights are frozen (pretrained early layers)
                if m.weight is not None and not m.weight.requires_grad:
                    continue
                momentums[m] = m.momentum
                m.reset_running_stats()
                m.momentum = None  # cumulative moving average

        if not momentums:
            self.wa_model.eval()
            return  # nothing to calibrate

        batches_processed = 0
        for batch in loader:
            images = batch[0].to(device)
            self.wa_model(images)
            batches_processed += 1
            if batches_processed >= max_batches:
                break

        for m, mom in momentums.items():
            m.momentum = mom
        self.wa_model.eval()

    def get_model(self) -> nn.Module:
        """Returns the weight-averaged model."""
        return self.wa_model


def get_parameter_groups(model: nn.Module, weight_decay: float = DEFAULT_CONFIG["weight_decay"]) -> List[Dict]:
    """
    Separates weights (conv, linear) from normalization layers and biases.
    Applies weight decay exclusively to weights, with 0.0 weight decay on BatchNorm.
    """
    decay_params = []
    no_decay_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if 'batchnorm' in name.lower() or 'bn' in name.lower() or 'bias' in name.lower() or 'norm' in name.lower():
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    return [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0}
    ]
