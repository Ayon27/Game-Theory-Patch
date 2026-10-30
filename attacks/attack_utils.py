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


def project_l1_ball(delta: torch.Tensor, eps) -> torch.Tensor:
    """
    Exact Euclidean projection of each sample of `delta` onto {d : ||d||_1 <= eps}
    (Duchi et al., ICML 2008, sort-based). Samples already inside the ball are unchanged.
    `eps` is a float or a per-sample tensor broadcastable to [B].
    """
    bs = delta.size(0)
    v = delta.reshape(bs, -1)
    eps_t = torch.as_tensor(eps, dtype=v.dtype, device=v.device).reshape(-1)
    eps_t = eps_t.expand(bs) if eps_t.numel() == 1 else eps_t
    outside = v.abs().sum(1) > eps_t
    if not outside.any():
        return delta
    vo, eo = v[outside], eps_t[outside].unsqueeze(1)
    u, _ = torch.sort(vo.abs(), dim=1, descending=True)
    css = u.cumsum(1)
    ks = torch.arange(1, u.size(1) + 1, device=v.device, dtype=v.dtype)
    rho = (u - (css - eo) / ks > 0).sum(1, keepdim=True).clamp(min=1)  # condition holds on a prefix
    theta = (css.gather(1, rho - 1) - eo) / rho.to(v.dtype)
    out = v.clone()
    out[outside] = torch.sign(vo) * torch.clamp(vo.abs() - theta, min=0.0)
    return out.view_as(delta)


def project_l1(x_adv: torch.Tensor, x_orig: torch.Tensor, eps) -> torch.Tensor:
    """
    Projects x_adv onto the L1 eps-ball around x_orig (exact), then clamps to [0, 1].
    The clamp only shrinks |delta_i|, so the result stays feasible; it is not the exact
    projection onto the intersection of the ball and the box.
    """
    delta = project_l1_ball(x_adv - x_orig, eps)
    return torch.clamp(x_orig + delta, min=0.0, max=1.0)


def l1_sparse_direction(grad: torch.Tensor, x: torch.Tensor, sparsity: float = 0.01) -> torch.Tensor:
    """
    Steepest-ascent direction for L1 attacks (SLIDE, Tramer & Boneh, NeurIPS 2019):
    sign(grad) on the `sparsity` fraction of coordinates with the largest |grad|, ignoring
    coordinates that the [0, 1] box blocks, scaled to unit L1 norm per sample.
    """
    g = grad.clone()
    g[((x <= 0.0) & (g < 0)) | ((x >= 1.0) & (g > 0))] = 0.0
    bs = g.size(0)
    flat = g.reshape(bs, -1)
    k = max(1, int(round(sparsity * flat.size(1))))
    thr = flat.abs().topk(k, dim=1).values[:, -1:]
    d = torch.sign(flat) * ((flat.abs() >= thr) & (flat != 0)).to(flat.dtype)
    d = d / (d.abs().sum(1, keepdim=True) + 1e-12)
    return d.view_as(grad)
