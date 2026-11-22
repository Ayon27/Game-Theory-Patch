"""
Original TRADES (Zhang et al., ICML 2019) for PatchGuard.

PatchGuard's discriminator outputs one logit s_j per patch, i.e. 256 binary classifiers.
TRADES is applied to each of them exactly as to a 2-class classifier with logits [0, s_j]:

    L = sum_j BCE(s_j(x), m_j)                                   natural term (PatchGuard's clean loss)
      + beta * sum_j KL( Bern(sig s_j(x)) || Bern(sig s_j(x_adv)) )  robust term (replaces PatchGuard's adversarial BCE)
      + R_attn(x) + R_attn(x_adv)                                PatchGuard's attention regularizer, on both forwards

Both sums run over patches and are averaged over the images of the batch, so beta weighs one
patch's KL against the same patch's BCE, as in TRADES (softmax KL of [0, s] == Bernoulli KL of sig(s)).

x_adv maximizes the summed KL (TRADES inner problem), in eval mode, from x + 0.001 * N(0, I),
with signed L_inf steps projected on the eps-ball and clamped to [0, 1] after every step.
Step size and step count follow Project_Patch's pgd_attack: alpha = 2.5 * eps / num_iter.

The clean side of the KL is NOT detached in the outer loss (as in the official TRADES code).
"""

import torch
import torch.nn.functional as F

# Standard deviation of the TRADES random start (official TRADES code: 0.001 * randn).
TRADES_INIT_STD = 0.001


def bernoulli_kl_with_logits(s_ref, s_other):
    """
    Elementwise KL( Bern(sigmoid(s_ref)) || Bern(sigmoid(s_other)) ), computed in logit space.
    Exact, finite for any logits, and zero when s_other == s_ref. Its gradient w.r.t. s_other is
    sigmoid(s_other) - sigmoid(s_ref), so it does not vanish near the clean point (needed by the
    inner maximization, which starts 0.001 away from x). Not clamped: a clamp at 0 would zero the
    gradient of entries that round to a tiny negative value.
    """
    s_ref, s_other = s_ref.float(), s_other.float()
    q = torch.sigmoid(s_ref)
    return (q * (F.logsigmoid(s_ref) - F.logsigmoid(s_other))
            + (1.0 - q) * (F.logsigmoid(-s_ref) - F.logsigmoid(-s_other)))


def patch_kl(scores_natural, scores_adv):
    """Robust term: KL summed over patches, averaged over images (scalar)."""
    return bernoulli_kl_with_logits(scores_natural, scores_adv).sum(dim=1).mean()


def trades_pgd_attack(model, images, epsilon, num_iter, norm="linf", generator=None, init_std=TRADES_INIT_STD):
    """
    TRADES inner maximization: argmax_{||x' - x||_p <= eps} sum_j KL(p_j(x) || p_j(x')).
    Supports both L_inf and L_2 perturbation threat models:
      - 'linf': Signed gradient step with L_inf box projection [x - eps, x + eps].
      - 'l2'  : L2-normalized gradient step with projection onto the Euclidean eps-ball.

    model     : PatchGuard (forward(x) -> patch logits [B, N])
    images    : clean images in [0, 1], [B, C, H, W]
    epsilon   : perturbation radius (e.g. 8/255 for Linf, 1.5 for L2)
    num_iter  : number of PGD steps
    norm      : 'linf' or 'l2' (default: 'linf')
    generator : torch.Generator on the images' device for the random start. A dedicated
                generator keeps the global RNG streams (dropout, DataLoader, pseudo-anomalies)
                identical to Project_Patch's PatchGuard training.
    Returns x_adv (detached). Restores the model's train/eval mode and requires_grad flags.
    """
    if num_iter < 1:
        raise ValueError(f"TRADES attack needs num_iter >= 1, got {num_iter}")

    norm_type = norm.lower()
    if norm_type not in ["linf", "l_inf", "l2", "l_2"]:
        raise ValueError(f"Unsupported norm for TRADES: '{norm}'. Expected 'linf' or 'l2'.")

    was_training = model.training
    model.eval()

    # Only the input needs gradients; restore the original flags afterwards
    # (Project_Patch's pgd_attack sets every flag back to True instead).
    requires_grad = [p.requires_grad for p in model.parameters()]
    for param in model.parameters():
        param.requires_grad = False

    try:
        bs = images.shape[0]
        alpha = (2.5 * epsilon) / num_iter
        x_natural = images.clone().detach()

        # Fixed clean reference for the inner problem (eval mode, no dropout).
        with torch.no_grad():
            scores_natural = model(x_natural)

        # Random start: at x_adv == x the KL and its gradient are exactly 0, so a start at x
        # would never move.
        noise = torch.randn(x_natural.shape, generator=generator,
                            device=x_natural.device, dtype=x_natural.dtype)
        x_adv = x_natural + init_std * noise

        # Project random start to ensure it is strictly within the perturbation ball
        if norm_type in ["l2", "l_2"]:
            delta = x_adv - x_natural
            delta_norm = delta.view(bs, -1).norm(2, dim=-1, keepdim=True).view(bs, 1, 1, 1) + 1e-12
            factor = torch.clamp(epsilon / delta_norm, max=1.0)
            x_adv = torch.clamp(x_natural + delta * factor, 0.0, 1.0)
        else:
            x_adv = torch.min(torch.max(x_adv, x_natural - epsilon), x_natural + epsilon)
            x_adv = torch.clamp(x_adv, 0.0, 1.0)

        for _ in range(num_iter):
            x_adv = x_adv.detach().requires_grad_(True)
            loss_kl = bernoulli_kl_with_logits(scores_natural, model(x_adv)).sum()
            grad, = torch.autograd.grad(loss_kl, [x_adv])
            grad = grad.detach()

            if norm_type in ["linf", "l_inf"]:
                x_adv = x_adv.detach() + alpha * torch.sign(grad)
                x_adv = torch.min(torch.max(x_adv, x_natural - epsilon), x_natural + epsilon)
            else:  # L2 norm
                grad_norm = grad.view(bs, -1).norm(2, dim=-1, keepdim=True).view(bs, 1, 1, 1) + 1e-12
                x_adv = x_adv.detach() + alpha * (grad / grad_norm)
                delta = x_adv - x_natural
                delta_norm = delta.view(bs, -1).norm(2, dim=-1, keepdim=True).view(bs, 1, 1, 1) + 1e-12
                factor = torch.clamp(epsilon / delta_norm, max=1.0)
                x_adv = x_natural + delta * factor

            x_adv = torch.clamp(x_adv, 0.0, 1.0)

        return x_adv.detach()
    finally:
        for param, flag in zip(model.parameters(), requires_grad):
            param.requires_grad = flag
        if was_training:
            model.train()


def trades_branch_loss(model, images, masks, criterion, beta, use_reg, adv_train,
                       epsilon, num_iter, norm="linf", generator=None):
    """
    TRADES loss for one branch (normal or pseudo-anomalous images), in the caller's (train) mode.

    criterion : Project_Patch's Loss (BCE summed over patches, mean over images, + R_attn).
    Returns (loss, stats) with stats = {"natural", "kl", "reg_adv"} as floats.
    With adv_train=False this is exactly PatchGuard's clean loss.
    """
    x_adv = None
    if adv_train:
        # Attack before the training forwards, as in TRADES and Project_Patch
        # (no training graph is held in memory during the attack).
        x_adv = trades_pgd_attack(model, images, epsilon, num_iter, norm=norm, generator=generator)

    features, attn_weights = model.feature_extractor(images, use_reg)
    scores_natural = model.discriminator(features)
    loss_natural = criterion(scores_natural, masks, attn_weights)
    stats = {"natural": float(loss_natural.item()), "kl": 0.0, "reg_adv": 0.0}

    if not adv_train:
        return loss_natural, stats

    features_adv, attn_weights_adv = model.feature_extractor(x_adv, use_reg)
    scores_adv = model.discriminator(features_adv)
    loss_kl = patch_kl(scores_natural, scores_adv)  # clean side not detached (official TRADES)

    # PatchGuard regularizes the attention of the adversarial forward too, with weight 1.
    reg_adv = criterion.reg(attn_weights_adv) if attn_weights_adv is not None else 0.0

    loss = loss_natural + beta * loss_kl + reg_adv
    stats["kl"] = float(loss_kl.item())
    stats["reg_adv"] = float(reg_adv.item()) if torch.is_tensor(reg_adv) else float(reg_adv)
    return loss, stats
