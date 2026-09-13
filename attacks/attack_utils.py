"""
Adversarial Perturbation & Projection Utilities
===============================================
Provides projection operations onto Linf, L2, and L1 balls,
momentum accumulators, and gradient normalization functions.
"""

import torch


def project_linf(x_adv: torch.Tensor, x_orig: torch.Tensor, eps: float) -> torch.Tensor:
    """Projects x_adv onto the L_inf epsilon-ball around x_orig and clamps to [0, 1]."""
    delta = torch.clamp(x_adv - x_orig, min=-eps, max=eps)
    return torch.clamp(x_orig + delta, min=0.0, max=1.0)


def project_l2(x_adv: torch.Tensor, x_orig: torch.Tensor, eps: float) -> torch.Tensor:
    """Projects x_adv onto the L2 epsilon-ball around x_orig and clamps to [0, 1]."""
    delta = x_adv - x_orig
    norm = torch.norm(delta.view(delta.size(0), -1), p=2, dim=1).view(-1, 1, 1, 1)
    factor = torch.clamp(eps / (norm + 1e-12), max=1.0)
    delta = delta * factor
    return torch.clamp(x_orig + delta, min=0.0, max=1.0)


def project_l1(x_adv: torch.Tensor, x_orig: torch.Tensor, eps: float) -> torch.Tensor:
    """Projects x_adv onto the L1 epsilon-ball around x_orig and clamps to [0, 1]."""
    delta = x_adv - x_orig
    abs_delta = torch.abs(delta)
    l1_norm = abs_delta.view(delta.size(0), -1).sum(dim=1).view(-1, 1, 1, 1)
    factor = torch.clamp(eps / (l1_norm + 1e-12), max=1.0)
    delta = delta * factor
    return torch.clamp(x_orig + delta, min=0.0, max=1.0)
