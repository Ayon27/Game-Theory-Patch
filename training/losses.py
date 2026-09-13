"""
Unified Loss Functions for Adversarial Training, Attacks, and Evaluation
========================================================================
Includes TRADES loss formulation (Zhang et al., 2019 / Wang et al., 2023),
Smooth Cross-Entropy loss, Patch-level BCE, and Patch-level Attack objectives.
"""

from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

def _project_linf(x_adv: torch.Tensor, x_orig: torch.Tensor, eps: float) -> torch.Tensor:
    """Projects x_adv onto the L_inf epsilon-ball around x_orig and clamps to [0, 1]."""
    delta = torch.clamp(x_adv - x_orig, min=-eps, max=eps)
    return torch.clamp(x_orig + delta, min=0.0, max=1.0)


class SmoothCrossEntropyLoss(nn.Module):
    """
    Cross-Entropy with Label Smoothing (identical to DM-Improves-AT).
    """
    def __init__(self, smoothing: float = 0.1, label_smoothing: Optional[float] = None, reduction: str = 'mean'):
        super().__init__()
        if label_smoothing is not None:
            smoothing = label_smoothing
        self.smoothing = smoothing
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        n_classes = logits.size(-1)
        log_prob = F.log_softmax(logits, dim=-1)
        if target.dim() == 1:
            target_one_hot = F.one_hot(target, num_classes=n_classes).float()
        else:
            target_one_hot = target.float()

        # Smooth targets
        smooth_target = (1.0 - self.smoothing) * target_one_hot + (self.smoothing / n_classes)
        loss = -(smooth_target * log_prob).sum(dim=-1)

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        return loss


class PatchAnomalyLoss(nn.Module):
    """
    Binary Cross-Entropy loss over spatial patch scores.
    Normal patches have target 0.0, anomalous patches have target 1.0.
    """
    def __init__(self, pos_weight: float = 1.0):
        super().__init__()
        self.pos_weight = pos_weight

    def forward(self, patch_scores: torch.Tensor, patch_masks: torch.Tensor) -> torch.Tensor:
        loss_per_patch = F.binary_cross_entropy_with_logits(
            patch_scores,
            patch_masks,
            reduction='none'
        )
        return loss_per_patch.mean()


class PatchAttackLoss(nn.Module):
    """
    Patch-level adversarial attack objective function.
    Maximizes anomaly scores on normal background patches (inducing false alarms)
    and suppresses anomaly scores on genuine defect patches (inducing missed detections).
    """
    def __init__(self):
        super().__init__()

    def forward(self, patch_scores: torch.Tensor, patch_masks: torch.Tensor):
        zeros_count = (patch_masks == 0).sum(dim=1)
        non_zeros_count = (patch_masks != 0).sum(dim=1)

        normal_loss = ((1.0 - patch_masks) * patch_scores).sum(dim=1) / (zeros_count + 1e-8)
        anomalous_loss = (patch_masks * patch_scores).sum(dim=1) / (non_zeros_count + 1e-8)

        # Loss to maximize: increase normal scores, decrease anomalous scores
        loss_indiv = normal_loss - anomalous_loss
        return loss_indiv, loss_indiv.sum()


def track_bn_stats(model: nn.Module, track_stats: bool = True):
    """
    If track_stats=False, disables updating BN running mean and variance during
    inner perturbation generation (identical to DM-Improves-AT / Gowal et al., 2020).
    """
    for module in model.modules():
        if isinstance(module, (nn.BatchNorm2d, nn.BatchNorm1d)):
            module.track_running_stats = track_stats


def trades_loss(model: nn.Module,
                x_natural: torch.Tensor,
                y: Optional[torch.Tensor] = None,
                masks: Optional[torch.Tensor] = None,
                step_size: float = 2.0 / 255.0,
                epsilon: float = 8.0 / 255.0,
                perturb_steps: int = 10,
                beta: float = 5.0,
                label_smoothing: float = 0.1,
                mode: str = "both") -> Tuple[torch.Tensor, dict]:
    """
    TRADES Training Loss formulation adapted from DM-Improves-AT (Wang et al., 2023).
    Minimizes:
        L_trades = L_clean(x_natural) + beta * L_robust(x_adv, x_natural)
    where x_adv maximizes the KL divergence between clean and perturbed predictions.
    """
    criterion_ce = SmoothCrossEntropyLoss(smoothing=label_smoothing)
    criterion_kl = nn.KLDivLoss(reduction='batchmean')
    criterion_patch_bce = PatchAnomalyLoss()

    was_training = model.training
    model.train()
    track_bn_stats(model, False)

    # Disable BN tracking during perturbation generation
    x_orig = x_natural.clone().detach()
    delta = torch.empty_like(x_natural).uniform_(-epsilon, epsilon)
    x_adv = torch.clamp(x_orig + delta, 0.0, 1.0).detach()

    # Precompute clean reference output (detached)
    with torch.no_grad():
        clean_out = model(x_natural)
        if mode == "image":
            p_natural = F.softmax(clean_out if not isinstance(clean_out, tuple) else clean_out[0], dim=-1)
        elif mode == "patch":
            p_natural = torch.sigmoid(clean_out if not isinstance(clean_out, tuple) else clean_out[1])
        else:
            p_natural_img = F.softmax(clean_out[0], dim=-1)
            p_natural_patch = torch.sigmoid(clean_out[1])

    # ─── Inner Maximization (TRADES Attack) ───
    for _ in range(perturb_steps):
        x_adv.requires_grad_(True)
        out_adv = model(x_adv)

        if mode == "image":
            logits_adv = out_adv if not isinstance(out_adv, tuple) else out_adv[0]
            loss_kl = criterion_kl(F.log_softmax(logits_adv, dim=-1), p_natural)
        elif mode == "patch":
            scores_adv = out_adv if not isinstance(out_adv, tuple) else out_adv[1]
            loss_kl = F.binary_cross_entropy_with_logits(scores_adv, p_natural)
        else:
            logits_adv, scores_adv = out_adv
            loss_kl = criterion_kl(F.log_softmax(logits_adv, dim=-1), p_natural_img) + \
                      F.binary_cross_entropy_with_logits(scores_adv, p_natural_patch)

        grad = torch.autograd.grad(loss_kl, x_adv)[0]
        x_adv = x_adv.detach() + step_size * torch.sign(grad.detach())
        x_adv = _project_linf(x_adv, x_orig, epsilon).detach()

    track_bn_stats(model, True)
    if not was_training:
        model.eval()

    # ─── Outer Minimization (TRADES Objective) ───
    outputs_clean = model(x_natural)
    outputs_adv = model(x_adv)

    if mode == "image":
        logits_clean = outputs_clean if not isinstance(outputs_clean, tuple) else outputs_clean[0]
        logits_adv = outputs_adv if not isinstance(outputs_adv, tuple) else outputs_adv[0]

        loss_clean = criterion_ce(logits_clean, y) if y is not None else 0.0
        loss_robust = criterion_kl(F.log_softmax(logits_adv, dim=-1), F.softmax(logits_clean, dim=-1).detach())
        loss_total = loss_clean + beta * loss_robust

    elif mode == "patch":
        scores_clean = outputs_clean if not isinstance(outputs_clean, tuple) else outputs_clean[1]
        scores_adv = outputs_adv if not isinstance(outputs_adv, tuple) else outputs_adv[1]

        loss_clean = criterion_patch_bce(scores_clean, masks) if masks is not None else 0.0
        loss_robust = F.binary_cross_entropy_with_logits(scores_adv, torch.sigmoid(scores_clean).detach())
        loss_total = loss_clean + beta * loss_robust

    else:  # 'both'
        logits_clean, scores_clean = outputs_clean
        logits_adv, scores_adv = outputs_adv

        loss_clean_img = criterion_ce(logits_clean, y) if y is not None else 0.0
        loss_clean_patch = criterion_patch_bce(scores_clean, masks) if masks is not None else 0.0
        loss_clean = loss_clean_img + loss_clean_patch

        loss_robust_img = criterion_kl(F.log_softmax(logits_adv, dim=-1), F.softmax(logits_clean, dim=-1).detach())
        loss_robust_patch = F.binary_cross_entropy_with_logits(scores_adv, torch.sigmoid(scores_clean).detach())
        loss_robust = loss_robust_img + loss_robust_patch

        loss_total = loss_clean + beta * loss_robust

    c_loss = float(loss_clean.item()) if isinstance(loss_clean, torch.Tensor) else float(loss_clean)
    r_loss = float(loss_robust.item()) if isinstance(loss_robust, torch.Tensor) else float(loss_robust)
    t_loss = float(loss_total.item())
    metrics = {
        "loss_total": t_loss,
        "loss": t_loss,
        "loss_clean": c_loss,
        "clean_loss": c_loss,
        "loss_robust": r_loss,
        "robust_loss": r_loss,
    }
    return loss_total, metrics


class UnifiedLoss(nn.Module):
    """
    Unified loss handler that dispatches to image classification (CE),
    patch anomaly scoring (BCE), or both, maintaining strict consistency.
    """
    def __init__(self, mode: str = "both", alpha_patch: float = 1.0, alpha_image: float = 1.0, label_smoothing: float = 0.0):
        super().__init__()
        self.mode = mode
        self.alpha_patch = alpha_patch
        self.alpha_image = alpha_image
        self.ce_loss_fn = SmoothCrossEntropyLoss(smoothing=label_smoothing) if label_smoothing > 0 else nn.CrossEntropyLoss()
        self.patch_loss_fn = PatchAnomalyLoss()

    def forward(self, model_outputs, image_labels=None, patch_masks=None):
        if self.mode == "image":
            logits = model_outputs if not isinstance(model_outputs, tuple) else model_outputs[0]
            return self.ce_loss_fn(logits, image_labels)

        elif self.mode == "patch":
            patch_scores = model_outputs if not isinstance(model_outputs, tuple) else model_outputs[1]
            return self.patch_loss_fn(patch_scores, patch_masks)

        else:  # 'both'
            logits, patch_scores = model_outputs
            loss_img = self.ce_loss_fn(logits, image_labels) if image_labels is not None else 0.0
            loss_patch = self.patch_loss_fn(patch_scores, patch_masks) if patch_masks is not None else 0.0
            return self.alpha_image * loss_img + self.alpha_patch * loss_patch
