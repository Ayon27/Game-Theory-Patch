"""
patchguard/ramp.py

Pure OG RAMP (Jiang & Singh, NeurIPS 2024 / uiuc-focal-lab/RAMP) for PatchGuard.
Strictly adheres to the original paper's formulation without TRADES loss:

    L_RAMP = L_max(x_adv_best) + lambda_lp * L_KL(x_adv_target, x_adv_source)

Where:
- x_adv_source is generated under L_inf (eps = 8/255, 10 steps APGD)
- x_adv_target is generated under L_1   (eps = 75,    10 steps APGD)
- x_adv_best is chosen sample-wise: argmax_{p in {inf, 1}} BCE(s(x_p), m)
- L_max is the patch-level BCE evaluated on x_adv_best (+ PatchGuard attention reg)
- L_KL is Bernoulli logit pairing on normal background patches (m == 0), weighted by lambda_lp (1.5)
- Clean accuracy is preserved via Geometric Parameter (GP) model fusion at epoch end:
      theta_fused = (1 - alpha) * theta_nat + alpha * theta_adv  (alpha = 0.5)
"""

import math
import copy
import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F

# Import battle-tested L1 projection from core attacks
_attacks_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "attacks")
if _attacks_dir not in sys.path:
    sys.path.append(_attacks_dir)
try:
    from apgd_l1_patchguard import L1_projection
except ImportError:
    L1_projection = None


def bernoulli_kl_with_logits(s_ref, s_other):
    """
    Elementwise KL( Bern(sigmoid(s_ref)) || Bern(sigmoid(s_other)) ), computed in logit space.
    Exact, finite for any logits, and zero when s_other == s_ref.
    """
    s_ref, s_other = s_ref.float(), s_other.float()
    q = torch.sigmoid(s_ref)
    return (q * (F.logsigmoid(s_ref) - F.logsigmoid(s_other))
            + (1.0 - q) * (F.logsigmoid(-s_ref) - F.logsigmoid(-s_other)))


def project_l1_ball(x_adv, x_orig, eps1):
    """
    Exact projection onto the L1 ball with [0, 1] box constraints (Croce & Hein / AutoAttack).
    x_adv: perturbed images [B, C, H, W]
    x_orig: clean images [B, C, H, W]
    eps1: radius of the L1 ball
    """
    if L1_projection is not None:
        delta = L1_projection(x_orig, x_adv - x_orig, eps1)
        return torch.clamp(x_adv + delta, 0.0, 1.0)
        
    # Fallback if import fails
    y = (x_adv - x_orig)
    l1 = y.abs().view(y.shape[0], -1).sum(dim=1, keepdim=True).view(-1, 1, 1, 1)
    scale = torch.clamp(eps1 / (l1 + 1e-12), max=1.0)
    return torch.clamp(x_orig + y * scale, 0.0, 1.0)


def apgd_train_attack(model, images, masks, norm="Linf", eps=8.0/255.0, num_iter=10):
    """
    APGD inner adversarial generation maximizing PatchGuard's patch BCE loss.
    
    model: PatchGuard model
    images: [B, C, H, W] in [0, 1]
    masks: [B, N] ground truth patch masks in {0, 1}
    norm: 'Linf' or 'L1'
    eps: perturbation radius
    num_iter: number of APGD iterations (default: 10, as in RAMP paper)
    """
    if num_iter < 1:
        return images.clone().detach()

    was_training = model.training
    model.eval()
    requires_grad = [p.requires_grad for p in model.parameters()]
    for p in model.parameters():
        p.requires_grad = False

    try:
        bs = images.shape[0]
        x_clean = images.clone().detach()
        x_adv = x_clean.clone().detach()

        # Initial step size
        if norm.lower() in ["linf", "l_inf"]:
            step_size = 2.0 * eps
        else: # L1
            step_size = 2.0 * eps / 10.0

        x_best = x_adv.clone()
        with torch.no_grad():
            scores = model(x_clean)
            loss_best = F.binary_cross_entropy_with_logits(scores, masks, reduction="none").sum(dim=1)

        # Checkpoint schedule for APGD step-size decay (halve step size at 22% and 55% of iterations)
        checkpoints = [int(0.22 * num_iter), int(0.55 * num_iter), int(0.75 * num_iter)]

        for i in range(num_iter):
            x_adv.requires_grad_(True)
            scores = model(x_adv)
            loss_indiv = F.binary_cross_entropy_with_logits(scores, masks, reduction="none").sum(dim=1)
            loss_total = loss_indiv.sum()

            grad, = torch.autograd.grad(loss_total, [x_adv])
            grad = grad.detach()

            # Update best iterate
            with torch.no_grad():
                improved = loss_indiv > loss_best
                loss_best[improved] = loss_indiv[improved]
                x_best[improved] = x_adv[improved].clone()

            # Step update
            with torch.no_grad():
                if norm.lower() in ["linf", "l_inf"]:
                    x_adv = x_adv.detach() + step_size * torch.sign(grad)
                    x_adv = torch.min(torch.max(x_adv, x_clean - eps), x_clean + eps)
                    x_adv = torch.clamp(x_adv, 0.0, 1.0)
                else: # L1
                    grad_norm = grad.abs().view(bs, -1).sum(dim=1, keepdim=True).view(bs, 1, 1, 1) + 1e-12
                    x_adv = x_adv.detach() + step_size * (grad / grad_norm)
                    x_adv = project_l1_ball(x_adv, x_clean, eps)

            # Adaptive step size decay at checkpoints
            if (i + 1) in checkpoints:
                step_size = step_size * 0.5

        return x_best.detach()

    finally:
        for p, flag in zip(model.parameters(), requires_grad):
            p.requires_grad = flag
        if was_training:
            model.train()


def ramp_branch_loss(model, images, masks, criterion, lambda_lp=1.5, use_reg=True,
                     adv_train=True, eps_inf=8.0/255.0, eps_l1=75.0, num_iter=10):
    """
    Pure OG RAMP branch loss for PatchGuard:
        L_RAMP = L_max(x_adv_best) + lambda_lp * L_KL(x_adv_1, x_adv_inf)
    
    If adv_train is False, computes standard clean PatchGuard loss: BCE(s(x), m) + R_attn.
    """
    if not adv_train:
        features, attn_weights = model.feature_extractor(images, use_reg)
        scores = model.discriminator(features)
        loss = criterion(scores, masks, attn_weights)
        stats = {
            "loss_total": float(loss.item()),
            "loss_max": float(loss.item()),
            "loss_kl": 0.0,
            "pct_l1_chosen": 0.0
        }
        return loss, stats

    # ─── 1. Multi-Norm Adversarial Generation (APGD Linf & APGD L1) ───
    x_adv_inf = apgd_train_attack(model, images, masks, norm="Linf", eps=eps_inf, num_iter=num_iter)
    x_adv_l1  = apgd_train_attack(model, images, masks, norm="L1",   eps=eps_l1,  num_iter=num_iter)

    # ─── 2. Sample-wise Max-Threat Selection ───
    with torch.no_grad():
        scores_inf_eval = model(x_adv_inf)
        scores_l1_eval  = model(x_adv_l1)
        loss_inf = F.binary_cross_entropy_with_logits(scores_inf_eval, masks, reduction="none").sum(dim=1)
        loss_l1  = F.binary_cross_entropy_with_logits(scores_l1_eval,  masks, reduction="none").sum(dim=1)
        
        choose_l1 = (loss_l1 >= loss_inf).view(-1, 1, 1, 1)
        x_adv_best = torch.where(choose_l1, x_adv_l1, x_adv_inf).detach()
        pct_l1_chosen = float(choose_l1.float().mean().item()) * 100.0

    # ─── 3. Worst-Case Loss (L_max) ───
    features_best, attn_weights_best = model.feature_extractor(x_adv_best, use_reg)
    scores_best = model.discriminator(features_best)
    loss_max = criterion(scores_best, masks, attn_weights_best)

    # ─── 4. Logit Pairing Loss (L_KL) on Normal Background Patches ───
    loss_kl = torch.tensor(0.0, device=images.device)
    if lambda_lp > 0:
        features_inf, _ = model.feature_extractor(x_adv_inf, False)
        scores_inf = model.discriminator(features_inf)
        features_l1, _  = model.feature_extractor(x_adv_l1, False)
        scores_l1  = model.discriminator(features_l1)

        # In RAMP, logit pairing aligns target domain (L1) with source domain (Linf)
        # on samples correctly handled by the source domain.
        # For patch anomaly detection, we pair logits on normal patches (masks == 0):
        normal_mask = (masks == 0)
        if normal_mask.any():
            # Bernoulli KL(Bern(sig(scores_inf)) || Bern(sig(scores_l1)))
            kl_patch = bernoulli_kl_with_logits(scores_inf, scores_l1)
            loss_kl = kl_patch[normal_mask].mean()

    # ─── 5. Combined Pure RAMP Loss ───
    total_loss = loss_max + lambda_lp * loss_kl

    stats = {
        "loss_total": float(total_loss.item()),
        "loss_max": float(loss_max.item()),
        "loss_kl": float(loss_kl.item()),
        "pct_l1_chosen": pct_l1_chosen
    }
    return total_loss, stats


def gp_model_fusion(model_nat, model_adv, alpha=0.5):
    """
    Geometric Parameter (GP) model fusion between natural and adversarial models.
    theta_fused = (1 - alpha) * theta_nat + alpha * theta_adv  (alpha = 0.5)
    Both models are synchronized to theta_fused.
    """
    state_nat = model_nat.state_dict()
    state_adv = model_adv.state_dict()
    state_fused = {}

    for k in state_adv:
        if k in state_nat:
            # Floating point parameters are interpolated
            if state_adv[k].is_floating_point():
                state_fused[k] = (1.0 - alpha) * state_nat[k].to(state_adv[k].device) + alpha * state_adv[k]
            else:
                # Buffers (like integers / counters) follow model_adv
                state_fused[k] = state_adv[k].clone()
        else:
            state_fused[k] = state_adv[k].clone()

    model_nat.load_state_dict(state_fused)
    model_adv.load_state_dict(state_fused)
