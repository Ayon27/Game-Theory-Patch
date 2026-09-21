"""
Unified Adversarial Attack Suite
================================
Supports PGD, APGD (Linf, L2, L1), MIM (Momentum Iterative Method), and
AE-SAGA (Adversarial Ensemble Self-Attention Gradient Attack).
Aligned with both Image-level classification and Patch-level anomaly detection.
"""

import math
import torch
import torch.nn.functional as F
from typing import List, Optional, Union

from configs.default_config import DEFAULT_CONFIG
from .attack_utils import project_linf, project_l2, project_l1


class PatchAttackLoss(torch.nn.Module):
    """
    Patch-level adversarial attack objective function.
    Maximizes anomaly scores on normal background patches (inducing false alarms)
    and suppresses anomaly scores on genuine defect patches (inducing missed detections).
    """
    def forward(self, patch_scores: torch.Tensor, patch_masks: torch.Tensor):
        zeros_count = torch.clamp((patch_masks == 0).sum(dim=1).float(), min=1.0)
        non_zeros_count = torch.clamp((patch_masks != 0).sum(dim=1).float(), min=1.0)
        has_zeros = ((patch_masks == 0).sum(dim=1) > 0).float()
        has_non_zeros = ((patch_masks != 0).sum(dim=1) > 0).float()
        normal_loss = (((1.0 - patch_masks) * patch_scores).sum(dim=1) / zeros_count) * has_zeros
        anomalous_loss = ((patch_masks * patch_scores).sum(dim=1) / non_zeros_count) * has_non_zeros
        loss_indiv = normal_loss - anomalous_loss
        return loss_indiv, loss_indiv.sum()


_patch_attack_loss = PatchAttackLoss()


def compute_attack_loss(model: torch.nn.Module,
                        images: torch.Tensor,
                        labels: Optional[torch.Tensor] = None,
                        masks: Optional[torch.Tensor] = None,
                        mode: str = DEFAULT_CONFIG["mode"]) -> torch.Tensor:
    """
    Computes the scalar attack loss to maximize for adversarial perturbation generation.
    Handles 'image', 'patch', and 'both' modes.
    """
    out = model(images)

    if mode == "image":
        logits = out if not isinstance(out, tuple) else out[0]
        if labels is None:
            labels = torch.zeros(images.size(0), dtype=torch.long, device=images.device)
        return F.cross_entropy(logits, labels)

    elif mode == "patch":
        scores = out if not isinstance(out, tuple) else out[1]
        if masks is None:
            masks = torch.zeros(images.size(0), scores.size(1), device=images.device)
        _, loss = _patch_attack_loss(scores, masks)
        return loss

    else:  # 'both'
        if isinstance(out, tuple):
            logits, scores = out
        else:
            logits, scores = out, None

        loss = 0.0
        if logits is not None and labels is not None:
            loss = loss + F.cross_entropy(logits, labels)
        if scores is not None and masks is not None:
            _, p_loss = _patch_attack_loss(scores, masks)
            loss = loss + p_loss
        return loss if isinstance(loss, torch.Tensor) else torch.tensor(0.0, device=images.device, requires_grad=True)


def generate_pgd_adversarial(model: torch.nn.Module,
                             images: torch.Tensor,
                             labels: Optional[torch.Tensor] = None,
                             masks: Optional[torch.Tensor] = None,
                             epsilon: float = DEFAULT_CONFIG["epsilon_test"],
                             steps: int = DEFAULT_CONFIG["step_test"],
                             step_size: Optional[float] = None,
                             mode: str = DEFAULT_CONFIG["mode"],
                             norm: str = "linf",
                             random_start: bool = True) -> torch.Tensor:
    """
    Projected Gradient Descent (PGD) attack for Linf or L2 balls.
    """
    step_size = step_size or (2.5 * epsilon / steps)
    x_orig = images.clone().detach()

    if random_start:
        if norm == "linf":
            delta = torch.empty_like(images).uniform_(-epsilon, epsilon)
            x_adv = torch.clamp(x_orig + delta, 0.0, 1.0).detach()
        else:
            delta = torch.randn_like(images)
            x_adv = project_l2(x_orig + delta * 0.5 * epsilon, x_orig, epsilon).detach()
    else:
        x_adv = x_orig.clone().detach()

    was_training = model.training
    model.eval()

    for _ in range(steps):
        x_adv.requires_grad = True
        loss = compute_attack_loss(model, x_adv, labels, masks, mode=mode)
        grad = torch.autograd.grad(loss, x_adv)[0].detach()

        if norm == "linf":
            x_next = x_adv + step_size * grad.sign()
            x_adv = project_linf(x_next, x_orig, epsilon).detach()
        else:
            # L2 project
            grad_norm = torch.norm(grad.view(grad.size(0), -1), p=2, dim=1).view(-1, 1, 1, 1) + 1e-12
            x_next = x_adv + step_size * (grad / grad_norm)
            x_adv = project_l2(x_next, x_orig, epsilon).detach()

    if was_training:
        model.train()

    return x_adv


def generate_mim_adversarial(model: torch.nn.Module,
                             images: torch.Tensor,
                             labels: Optional[torch.Tensor] = None,
                             masks: Optional[torch.Tensor] = None,
                             epsilon: float = DEFAULT_CONFIG["epsilon_test"],
                             steps: int = DEFAULT_CONFIG["step_test"],
                             decay: float = 0.5,
                             mode: str = DEFAULT_CONFIG["mode"]) -> torch.Tensor:
    """
    Momentum Iterative Method (MIM) attack with velocity vector accumulation.
    """
    step_size = epsilon / steps
    x_orig = images.clone().detach()
    x_adv = x_orig.clone().detach()
    velocity = torch.zeros_like(images)

    was_training = model.training
    model.eval()

    for _ in range(steps):
        x_adv.requires_grad = True
        loss = compute_attack_loss(model, x_adv, labels, masks, mode=mode)
        grad = torch.autograd.grad(loss, x_adv)[0].detach()

        # Momentum update: L1 normalize gradient and accumulate
        l1_norm = torch.norm(grad.view(grad.size(0), -1), p=1, dim=1).view(-1, 1, 1, 1) + 1e-12
        velocity = decay * velocity + (grad / l1_norm)

        x_next = x_adv + step_size * velocity.sign()
        x_adv = project_linf(x_next, x_orig, epsilon).detach()

    if was_training:
        model.train()

    return x_adv


def generate_apgd_adversarial(model: torch.nn.Module,
                              images: torch.Tensor,
                              labels: Optional[torch.Tensor] = None,
                              masks: Optional[torch.Tensor] = None,
                              epsilon: float = DEFAULT_CONFIG["epsilon_test"],
                              n_iter: int = DEFAULT_CONFIG["apgd_n_iter"],
                              n_restarts: int = DEFAULT_CONFIG["apgd_restarts"],
                              norm: str = "linf",
                              mode: str = DEFAULT_CONFIG["mode"],
                              rho: float = 0.75,
                              alpha: float = 0.75) -> torch.Tensor:
    """
    Auto-PGD (APGD) with adaptive step size and checkpoint halving schedule.
    """
    bs = images.size(0)
    device = images.device
    x_orig = images.clone().detach()

    # Build checkpoint schedule
    w_schedule = [0]
    p_prev2, p_prev1 = 0.0, 0.22
    w_schedule.append(int(p_prev1 * n_iter))
    while w_schedule[-1] < n_iter:
        delta = max(p_prev1 - p_prev2 - 0.03, 0.06)
        p_next = p_prev1 + delta
        w_schedule.append(int(p_next * n_iter))
        p_prev2, p_prev1 = p_prev1, p_next

    best_x_adv = x_orig.clone()
    best_loss = torch.full((bs,), -float('inf'), device=device)

    was_training = model.training
    model.eval()

    for restart in range(n_restarts):
        if restart > 0:
            delta = torch.empty_like(images).uniform_(-epsilon, epsilon)
            x_k = torch.clamp(x_orig + delta, 0.0, 1.0).detach()
        else:
            x_k = x_orig.clone().detach()

        eta = torch.full((bs, 1, 1, 1), 2.0 * epsilon, device=device)
        improvement = torch.zeros(bs, device=device, dtype=torch.int32)
        x_prev = x_k.clone()
        ckpt_ptr = 1

        with torch.no_grad():
            f_max = compute_attack_loss(model, x_k, labels, masks, mode=mode)
            if not isinstance(f_max, torch.Tensor) or f_max.dim() == 0:
                f_max = torch.full((bs,), float(f_max), device=device)

        prev_eta = eta.clone()
        prev_f_max = f_max.clone()
        x_max = x_k.clone()

        for k in range(1, n_iter):
            x_k.requires_grad = True
            loss_scalar = compute_attack_loss(model, x_k, labels, masks, mode=mode)
            grad = torch.autograd.grad(loss_scalar, x_k)[0].detach()

            # Gradient step + momentum
            if norm == "linf":
                z_next = project_linf(x_k + eta * grad.sign(), x_orig, epsilon)
                x_next = project_linf(x_k + alpha * (z_next - x_k) + (1 - alpha) * (x_k - x_prev), x_orig, epsilon).detach()
            elif norm == "l2":
                norm_grad = torch.norm(grad.view(grad.size(0), -1), p=2, dim=1).view(-1, 1, 1, 1) + 1e-12
                z_next = project_l2(x_k + eta * (grad / norm_grad), x_orig, epsilon)
                x_next = project_l2(x_k + alpha * (z_next - x_k) + (1 - alpha) * (x_k - x_prev), x_orig, epsilon).detach()
            else:  # l1
                z_next = project_l1(x_k + eta * grad.sign(), x_orig, epsilon)
                x_next = project_l1(x_k + alpha * (z_next - x_k) + (1 - alpha) * (x_k - x_prev), x_orig, epsilon).detach()

            with torch.no_grad():
                f_curr = compute_attack_loss(model, x_next, labels, masks, mode=mode)
                if not isinstance(f_curr, torch.Tensor) or f_curr.dim() == 0:
                    f_curr = torch.full((bs,), float(f_curr), device=device)

            better = f_curr > f_max
            x_max[better] = x_next[better]
            f_max[better] = f_curr[better]
            improvement += better.to(torch.int32)

            # Adaptive halving check
            if ckpt_ptr < len(w_schedule) and k == w_schedule[ckpt_ptr]:
                interval = w_schedule[ckpt_ptr] - w_schedule[ckpt_ptr - 1]
                cond1 = improvement.float() < (rho * interval)
                cond2 = (eta == prev_eta).all(dim=(1, 2, 3)) & (f_max == prev_f_max)
                reduce = cond1 | cond2
                if reduce.any():
                    eta[reduce] /= 2.0
                    x_next[reduce] = x_max[reduce].clone()
                    x_k[reduce] = x_max[reduce].clone()
                improvement.zero_()
                prev_eta = eta.clone()
                prev_f_max = f_max.clone()
                ckpt_ptr += 1

            x_prev = x_k.clone()
            x_k = x_next.clone()

        # Update overall best across restarts
        improved_restart = f_max > best_loss
        best_x_adv[improved_restart] = x_max[improved_restart].clone()
        best_loss[improved_restart] = f_max[improved_restart].clone()

    if was_training:
        model.train()

    return best_x_adv


def generate_ae_saga_adversarial(models: List[torch.nn.Module],
                                 images: torch.Tensor,
                                 labels: Optional[torch.Tensor] = None,
                                 masks: Optional[torch.Tensor] = None,
                                 epsilon: float = DEFAULT_CONFIG["epsilon_test"],
                                 steps: int = DEFAULT_CONFIG["step_test"],
                                 decay: float = 0.5,
                                 mode: str = DEFAULT_CONFIG["mode"]) -> torch.Tensor:
    """
    Adversarial Ensemble Self-Attention Gradient Attack (AE-SAGA)
    Jointly optimizes perturbations to defeat a mixed pool of defense experts.
    """
    x_orig = images.clone().detach()
    x_adv = x_orig.clone().detach()
    velocity = torch.zeros_like(images)
    step_size = epsilon / steps

    was_training = [m.training for m in models]
    for m in models:
        m.eval()

    for _ in range(steps):
        x_adv.requires_grad = True
        total_loss = 0.0
        for m in models:
            total_loss = total_loss + compute_attack_loss(m, x_adv, labels, masks, mode=mode)
        total_loss = total_loss / len(models)

        grad = torch.autograd.grad(total_loss, x_adv)[0].detach()

        # Momentum accumulation
        l1_norm = torch.norm(grad.view(grad.size(0), -1), p=1, dim=1).view(-1, 1, 1, 1) + 1e-12
        velocity = decay * velocity + (grad / l1_norm)

        x_next = x_adv + step_size * velocity.sign()
        x_adv = project_linf(x_next, x_orig, epsilon).detach()

    for m, tr in zip(models, was_training):
        if tr:
            m.train()

    return x_adv
