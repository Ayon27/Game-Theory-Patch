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

from configs.default_config import DEFAULT_CONFIG
from attacks.attack_utils import project_linf as _project_linf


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
    Binary Cross-Entropy loss over spatial patch scores with positive class weighting.
    Normal patches have target 0.0, anomalous patches have target 1.0.
    pos_weight balances rare anomaly patches (~2-5%) against normal patches (~95-98%).
    """
    def __init__(self, pos_weight: float = DEFAULT_CONFIG["pos_weight"]):
        super().__init__()
        self.pos_weight = float(pos_weight)

    def forward(self, patch_scores: torch.Tensor, patch_masks: torch.Tensor) -> torch.Tensor:
        pos_w = torch.tensor([self.pos_weight], device=patch_scores.device, dtype=patch_scores.dtype) if self.pos_weight != 1.0 else None
        loss_per_patch = F.binary_cross_entropy_with_logits(
            patch_scores,
            patch_masks,
            pos_weight=pos_w,
            reduction='none'
        )
        return loss_per_patch.mean()



def track_bn_stats(model: nn.Module, track_stats: bool = True):
    """
    If track_stats=False, disables updating BN running mean and variance during
    inner perturbation generation (identical to DM-Improves-AT / Gowal et al., 2020).
    """
    for module in model.modules():
        if isinstance(module, (nn.BatchNorm2d, nn.BatchNorm1d)):
            module.track_running_stats = track_stats


def _unpack_outputs(out, mode: str = "both"):
    """Normalize model output to (logits, patch_scores) tuple."""
    if isinstance(out, tuple):
        return out[0], out[1]
    if mode == "image":
        return out, None
    if mode == "patch":
        return None, out
    return out, None


def trades_loss(model: nn.Module,
                x_natural: torch.Tensor,
                y: Optional[torch.Tensor] = None,
                masks: Optional[torch.Tensor] = None,
                step_size: float = DEFAULT_CONFIG["step_size"],
                epsilon: float = DEFAULT_CONFIG["epsilon_train"],
                perturb_steps: int = DEFAULT_CONFIG["step_train"],
                beta: float = DEFAULT_CONFIG["beta"],
                label_smoothing: float = DEFAULT_CONFIG["ls"],
                pos_weight: float = DEFAULT_CONFIG["pos_weight"],
                mode: str = DEFAULT_CONFIG["mode"],
                use_reg: bool = DEFAULT_CONFIG["use_attention_reg"],
                reg_alpha: float = DEFAULT_CONFIG["reg_alpha"]) -> Tuple[torch.Tensor, dict]:
    """
    Multi-Task TRADES Training Loss formulation adapted from DM-Improves-AT (Wang et al., 2023).
    Minimizes:
        L_trades = L_clean(x_natural) + beta * L_robust(x_adv, x_natural)
    where:
        L_clean = SmoothCE(logits, y) + PatchBCE(scores, masks)
        L_robust = KL(logits_adv || logits_clean) + BernoulliKL(scores_adv || scores_clean)
    Uses exact Bernoulli KL divergence (BCE minus clean Shannon entropy) so robust loss strictly
    reaches 0.0 when x_adv == x_natural.
    """
    criterion_ce = SmoothCrossEntropyLoss(smoothing=label_smoothing) if label_smoothing > 0 else nn.CrossEntropyLoss()
    criterion_kl = nn.KLDivLoss(reduction='batchmean')
    criterion_patch_bce = PatchAnomalyLoss(pos_weight=pos_weight)

    was_training = model.training
    model.train()
    track_bn_stats(model, False)
    x_orig = x_natural.clone().detach()
    delta = torch.empty_like(x_natural).uniform_(-epsilon, epsilon)
    x_adv = torch.clamp(x_orig + delta, 0.0, 1.0).detach()

    # Precompute clean reference output (detached anchors) in FP32 for precision
    with torch.no_grad():
        with torch.amp.autocast(device_type="cuda", enabled=False):
            clean_logits, clean_scores = _unpack_outputs(model(x_natural.float()), mode)
        p_clean_img = F.softmax(clean_logits.float(), dim=-1) if clean_logits is not None else None
        p_clean_patch = torch.sigmoid(clean_scores.float()) if clean_scores is not None else None
        h_clean_patch = None
        if clean_scores is not None and p_clean_patch is not None:
            # Precompute clean Bernoulli entropy: H(p) = BCEWithLogits(s_clean, p) in FP32
            # Identical to -p*log(p) - (1-p)*log(1-p), but numerically stable against log(0)
            h_clean_patch = F.binary_cross_entropy_with_logits(
                clean_scores.float(), p_clean_patch.float(), reduction='none'
            )

    if torch.cuda.is_available():
        torch.clear_autocast_cache()

    # ─── Inner Maximization (Multi-Task TRADES Attack) ───
    for _ in range(perturb_steps):
        x_adv.requires_grad_(True)
        # Force FP32 for inner PGD loop to prevent BF16 gradient precision collapse
        with torch.amp.autocast(device_type="cuda", enabled=False):
            adv_logits, adv_scores = _unpack_outputs(model(x_adv.float()), mode)

            loss_kl = torch.tensor(0.0, device=x_adv.device, dtype=torch.float32)
            if adv_logits is not None and p_clean_img is not None:
                loss_kl = loss_kl + criterion_kl(
                    F.log_softmax(adv_logits.float(), dim=-1),
                    p_clean_img.float()
                )
            if adv_scores is not None and p_clean_patch is not None and h_clean_patch is not None:
                # Exact Bernoulli KL divergence: BCE(q, p) - H(p), clamped >= 0
                bce_adv = F.binary_cross_entropy_with_logits(
                    adv_scores.float(), p_clean_patch.float(), reduction='none'
                )
                patch_kl = torch.clamp(bce_adv - h_clean_patch.float(), min=0.0).mean()
                loss_kl = loss_kl + patch_kl

        grad = torch.autograd.grad(loss_kl, x_adv)[0]
        x_adv = x_adv.detach() + step_size * torch.sign(grad.detach())
        x_adv = _project_linf(x_adv, x_orig, epsilon).detach()

    track_bn_stats(model, True)
    if not was_training:
        model.eval()

    if torch.cuda.is_available():
        torch.clear_autocast_cache()

    # ─── Outer Minimization (TRADES Multi-Task Objective) ───
    supports_reg = hasattr(model, "get_attention_regularization_loss") or hasattr(getattr(model, "model", None), "get_attention_regularization_loss")
    logits_clean, scores_clean = _unpack_outputs(model(x_natural, use_reg=True) if (use_reg and supports_reg) else model(x_natural), mode)
    track_bn_stats(model, False)
    logits_adv, scores_adv = _unpack_outputs(model(x_adv), mode)
    track_bn_stats(model, True)

    loss_clean = 0.0
    loss_robust = 0.0
    reg_val = 0.0

    # 1. Clean Loss
    if logits_clean is not None and y is not None:
        loss_clean = loss_clean + criterion_ce(logits_clean, y)
    if scores_clean is not None and masks is not None:
        loss_clean = loss_clean + criterion_patch_bce(scores_clean, masks)

    # PatchGuard Attention Uniformity Regularization (ViT defense)
    if use_reg and hasattr(model, "get_attention_regularization_loss"):
        reg_loss = model.get_attention_regularization_loss()
        if reg_loss is not None and isinstance(reg_loss, torch.Tensor) and reg_loss.numel() > 0 and reg_loss.requires_grad:
            loss_clean = loss_clean + reg_alpha * reg_loss
            reg_val = float(reg_loss.item())

    # 2. Robust Invariance Loss (zero-centered: strictly 0.0 when adv == clean)
    if logits_clean is not None and logits_adv is not None:
        loss_robust = loss_robust + criterion_kl(
            F.log_softmax(logits_adv.float(), dim=-1),
            F.softmax(logits_clean.float(), dim=-1).detach()
        )
    if scores_clean is not None and scores_adv is not None:
        s_clean_f = scores_clean.float()
        s_adv_f = scores_adv.float()
        p_c_clean = torch.sigmoid(s_clean_f).detach()
        # Stable Bernoulli KL divergence: BCEWithLogits(s_adv, p) - BCEWithLogits(s_clean, p)
        # Evaluated in FP32 to prevent precision underflow / NaN in AMP (BF16/FP16)
        h_clean = F.binary_cross_entropy_with_logits(s_clean_f, p_c_clean, reduction='none')
        bce_adv = F.binary_cross_entropy_with_logits(s_adv_f, p_c_clean, reduction='none')
        # Clamp to >= 0 to prevent negative precision underflows
        patch_kl = torch.clamp(bce_adv - h_clean, min=0.0).mean()
        loss_robust = loss_robust + patch_kl

    loss_total = loss_clean + beta * loss_robust

    c_loss = float(loss_clean.item()) if isinstance(loss_clean, torch.Tensor) else float(loss_clean)
    r_loss = float(loss_robust.item()) if isinstance(loss_robust, torch.Tensor) else float(loss_robust)
    metrics = {
        "loss_total": float(loss_total.item()),
        "clean_loss": c_loss,
        "robust_loss": r_loss,
        "reg_loss": reg_val,
    }
    return loss_total, metrics


class UnifiedLoss(nn.Module):
    """
    Unified loss handler that dispatches to image classification (CE),
    patch anomaly scoring (BCE), or both, maintaining strict consistency.
    """
    def __init__(self,
                 mode: str = DEFAULT_CONFIG["mode"],
                 alpha_patch: float = 1.0,
                 alpha_image: float = 1.0,
                 label_smoothing: float = DEFAULT_CONFIG["ls"],
                 pos_weight: float = DEFAULT_CONFIG["pos_weight"]):
        super().__init__()
        self.mode = mode
        self.alpha_patch = alpha_patch
        self.alpha_image = alpha_image
        self.ce_loss_fn = SmoothCrossEntropyLoss(smoothing=label_smoothing) if label_smoothing > 0 else nn.CrossEntropyLoss()
        self.patch_loss_fn = PatchAnomalyLoss(pos_weight=pos_weight)

    def forward(self, model_outputs, image_labels=None, patch_masks=None):
        logits, patch_scores = _unpack_outputs(model_outputs, self.mode)
        loss = 0.0
        if logits is not None and image_labels is not None:
            loss = loss + self.alpha_image * self.ce_loss_fn(logits, image_labels)
        if patch_scores is not None and patch_masks is not None:
            loss = loss + self.alpha_patch * self.patch_loss_fn(patch_scores, patch_masks)
        return loss
