"""
Unified Adversarial Attack Suite
================================
White-box PGD (with restarts and best-iterate tracking), APGD (Croce & Hein, 2020),
MIM, AE-SAGA (ensemble), and black-box Square (Andriushchenko et al., 2020).

All attacks MAXIMIZE a per-sample objective returned by `attack_objective`:

    detection : (1 - 2y) * mean(top-k patch logits)
                Raises the image score of normal images and lowers it for anomalous
                ones -- the attack on the score that is actually reported (image AUROC).
    flip      : PatchGuard localization attack. Raises normal-patch logits and lowers
                anomalous-patch logits (pixel AUROC). Identical to rohban-lab/PatchGuard.
    head      : (1 - 2y) * (z_1 - z_0) on the image-classification head.
    ce        : cross-entropy of the image head.
    legacy    : pre-fix behaviour (ce for mode='image', flip for 'patch', ce+flip for 'both').

Objectives can be combined with '+', e.g. "detection+flip".
"""

from typing import List, Optional, Tuple
import math

import torch
import torch.nn.functional as F

from configs.default_config import DEFAULT_CONFIG
from .attack_utils import project_linf, project_l2, project_l1, l1_sparse_direction

# Fraction of coordinates updated per L1 step (SLIDE uses the 99th percentile of |grad|).
L1_SPARSITY = 0.01


# ─────────────────────────────── Objectives ───────────────────────────────

class PatchAttackLoss(torch.nn.Module):
    """
    Patch-level adversarial attack objective (PatchGuard localization attack).
    Maximizes anomaly scores on normal patches and suppresses scores on anomalous patches.
    Returns (per-sample loss [B], summed scalar).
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


def split_outputs(out, mode: str = "both") -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Normalize a model output to (logits, patch_scores)."""
    if isinstance(out, tuple):
        return out[0], out[1]
    if mode == "image":
        return out, None
    return None, out


def _legacy_objective(mode: str) -> str:
    return {"image": "ce", "patch": "flip"}.get(mode, "ce+flip")


def attack_objective(out,
                     labels: Optional[torch.Tensor],
                     patch_masks: Optional[torch.Tensor],
                     objective: str = "legacy",
                     mode: str = "both",
                     top_k: int = DEFAULT_CONFIG["top_k_patch"]) -> torch.Tensor:
    """Per-sample attack objective [B] to be MAXIMIZED."""
    logits, scores = split_outputs(out, mode)
    if objective == "legacy":
        objective = _legacy_objective(mode)
    objective = objective.replace("threat", "detection+flip")
    ref = scores if scores is not None else logits
    bs = ref.size(0)
    if labels is None:
        labels = torch.zeros(bs, dtype=torch.long, device=ref.device)
    sign = 1.0 - 2.0 * labels.float().view(-1)  # +1 normal, -1 anomalous

    total = torch.zeros(bs, device=ref.device, dtype=torch.float32)
    for term in objective.split("+"):
        term = term.strip()
        if term == "detection":
            if scores is None:
                raise ValueError("'detection' objective needs patch scores")
            k = min(top_k, scores.size(1))
            total = total + sign * scores.float().topk(k, dim=1).values.mean(1)
        elif term == "flip":
            if scores is None:
                raise ValueError("'flip' objective needs patch scores")
            pm = patch_masks if patch_masks is not None else torch.zeros_like(scores)
            total = total + _patch_attack_loss(scores.float(), pm.float())[0]
        elif term == "head":
            if logits is None:
                raise ValueError("'head' objective needs image logits")
            total = total + sign * (logits[:, 1] - logits[:, 0]).float()
        elif term == "ce":
            if logits is None:
                raise ValueError("'ce' objective needs image logits")
            total = total + F.cross_entropy(logits.float(), labels, reduction="none")
        else:
            raise ValueError(f"Unknown attack objective term '{term}'")
    return total


def compute_attack_loss(model: torch.nn.Module,
                        images: torch.Tensor,
                        labels: Optional[torch.Tensor] = None,
                        masks: Optional[torch.Tensor] = None,
                        mode: str = DEFAULT_CONFIG["mode"],
                        objective: str = "legacy",
                        top_k: int = DEFAULT_CONFIG["top_k_patch"],
                        reduction: str = "sum") -> torch.Tensor:
    """Attack objective for a batch: 'sum' (scalar, for gradients) or 'none' (per-sample)."""
    loss = attack_objective(model(images), labels, masks, objective, mode, top_k)
    return loss if reduction == "none" else loss.sum()


# ─────────────────────────────── Helpers ───────────────────────────────

def _project(x, x_orig, eps, norm):
    if norm == "linf":
        return project_linf(x, x_orig, eps)
    if norm == "l2":
        return project_l2(x, x_orig, eps)
    return project_l1(x, x_orig, eps)


def _random_init(x_orig, eps, norm):
    if norm == "linf":
        return torch.clamp(x_orig + torch.empty_like(x_orig).uniform_(-eps, eps), 0.0, 1.0)
    d = torch.randn_like(x_orig)
    p = 1 if norm == "l1" else 2
    d = d / (d.flatten(1).norm(p=p, dim=1).view(-1, 1, 1, 1) + 1e-12)  # unit norm in the attack's own norm
    r = torch.rand(x_orig.size(0), 1, 1, 1, device=x_orig.device)
    return _project(x_orig + d * r * eps, x_orig, eps, norm)


def _loss_and_grad(model, x, labels, masks, mode, objective, top_k):
    x = x.detach().clone().requires_grad_(True)
    loss = attack_objective(model(x), labels, masks, objective, mode, top_k)
    grad, = torch.autograd.grad(loss.sum(), x)
    return loss.detach(), grad.detach()


def _step(x, grad, step, norm, l1_sparsity=L1_SPARSITY):
    """Ascent step of length `step` measured in the attack norm."""
    if norm == "linf":
        return x + step * grad.sign()
    if norm == "l1":
        return x + step * l1_sparse_direction(grad, x, l1_sparsity)
    g = grad / (grad.flatten(1).norm(dim=1).view(-1, 1, 1, 1) + 1e-12)
    return x + step * g


class _ModeGuard:
    """Puts models in eval mode (unless keep_mode) and restores their state afterwards."""
    def __init__(self, models, keep_mode=False):
        self.models = models if isinstance(models, (list, tuple)) else [models]
        self.keep_mode = keep_mode

    def __enter__(self):
        self.states = [m.training for m in self.models]
        if not self.keep_mode:
            for m in self.models:
                m.eval()

    def __exit__(self, *exc):
        for m, st in zip(self.models, self.states):
            m.train(st)


# ─────────────────────────────── PGD ───────────────────────────────

def generate_pgd_adversarial(model: torch.nn.Module,
                             images: torch.Tensor,
                             labels: Optional[torch.Tensor] = None,
                             masks: Optional[torch.Tensor] = None,
                             epsilon: float = DEFAULT_CONFIG["epsilon_test"],
                             steps: int = DEFAULT_CONFIG["step_test"],
                             step_size: Optional[float] = None,
                             mode: str = DEFAULT_CONFIG["mode"],
                             norm: str = "linf",
                             random_start: bool = True,
                             objective: str = "legacy",
                             restarts: int = 1,
                             track_best: bool = False,
                             top_k: int = DEFAULT_CONFIG["top_k_patch"],
                             keep_mode: bool = False) -> torch.Tensor:
    """
    Projected Gradient Ascent on a per-sample objective.

    PatchGuard protocol : random_start=False, step_size=2.5*eps/steps, restarts=1, track_best=False.
    Strong protocol     : random_start=True, fixed step, restarts>1, track_best=True
                          (returns the per-sample best iterate over all steps and restarts).
    keep_mode=True keeps the model's current train/eval state (used to replicate training-time attacks).
    norm='l1' takes sparse SLIDE steps (top L1_SPARSITY of |grad|) with an exact L1-ball projection;
    step_size is then measured in L1 units (default 2.5 * eps / steps).
    """
    steps = max(int(steps), 1)
    step_size = step_size or (2.5 * epsilon / steps)
    x_orig = images.clone().detach()
    bs = x_orig.size(0)
    best_x = x_orig.clone()
    best_l = torch.full((bs,), -float("inf"), device=x_orig.device)

    with _ModeGuard(model, keep_mode):
        for r in range(max(int(restarts), 1)):
            x_adv = _random_init(x_orig, epsilon, norm) if (random_start or r > 0) else x_orig.clone()
            for _ in range(steps):
                loss, grad = _loss_and_grad(model, x_adv, labels, masks, mode, objective, top_k)
                if track_best:
                    better = loss > best_l
                    best_l = torch.where(better, loss, best_l)
                    best_x[better] = x_adv[better]
                x_adv = _project(_step(x_adv, grad, step_size, norm), x_orig, epsilon, norm).detach()
            if track_best:
                with torch.no_grad():
                    loss = attack_objective(model(x_adv), labels, masks, objective, mode, top_k)
                better = loss > best_l
                best_l = torch.where(better, loss, best_l)
                best_x[better] = x_adv[better]
            else:
                best_x = x_adv
    return best_x.detach()


# ─────────────────────────────── APGD ───────────────────────────────

def _apgd_checkpoints(n_iter: int) -> List[int]:
    p = [0.0, 0.22]
    while p[-1] < 1.0:
        p.append(p[-1] + max(p[-1] - p[-2] - 0.03, 0.06))
    return sorted({int(math.ceil(pj * n_iter)) for pj in p[1:] if math.ceil(pj * n_iter) < n_iter})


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
                              alpha: float = 0.75,
                              objective: str = "legacy",
                              top_k: int = DEFAULT_CONFIG["top_k_patch"]) -> torch.Tensor:
    """
    Auto-PGD (Croce & Hein, 2020) with momentum, per-sample step-size halving at the
    checkpoint schedule, and per-sample best-iterate tracking across restarts.
    norm='l1' reuses the sparse L1 step and exact L1 projection of PGD; it is not the
    dedicated APGD-L1 of Croce & Hein (2021).
    """
    n_iter = max(int(n_iter), 2)
    x_orig = images.clone().detach()
    bs = x_orig.size(0)
    dev = x_orig.device
    ckpts = set(_apgd_checkpoints(n_iter))
    best_x = x_orig.clone()
    best_l = torch.full((bs,), -float("inf"), device=dev)
    lg = lambda x: _loss_and_grad(model, x, labels, masks, mode, objective, top_k)  # noqa: E731

    with _ModeGuard(model):
        for _ in range(max(int(n_restarts), 1)):
            x = _random_init(x_orig, epsilon, norm)
            eta = torch.full((bs, 1, 1, 1), 2.0 * epsilon, device=dev)
            l, g = lg(x)
            xb, lb, gb = x.clone(), l.clone(), g.clone()

            x_prev = x.clone()
            x = _project(_step(x, g, eta, norm), x_orig, epsilon, norm)
            l_new, g = lg(x)
            count = (l_new > l).float()
            better = l_new > lb
            xb[better], lb[better], gb[better] = x[better], l_new[better], g[better]
            l = l_new
            eta_ckpt, lb_ckpt, k_last = eta.clone(), lb.clone(), 1

            for k in range(1, n_iter - 1):
                z = _project(_step(x, g, eta, norm), x_orig, epsilon, norm)
                x_new = _project(x + alpha * (z - x) + (1.0 - alpha) * (x - x_prev), x_orig, epsilon, norm)
                l_new, g_new = lg(x_new)
                count += (l_new > l).float()
                better = l_new > lb
                xb[better], lb[better], gb[better] = x_new[better], l_new[better], g_new[better]
                x_prev, x, l, g = x, x_new, l_new, g_new

                if (k + 1) in ckpts:
                    h = (k + 1) - k_last
                    cond1 = count < rho * h
                    cond2 = (eta.view(-1) == eta_ckpt.view(-1)) & (lb == lb_ckpt)
                    reduce = cond1 | cond2
                    if reduce.any():
                        eta[reduce] = eta[reduce] / 2.0
                        x[reduce], g[reduce], l[reduce] = xb[reduce], gb[reduce], lb[reduce]
                        x_prev[reduce] = x[reduce]
                    count.zero_()
                    eta_ckpt, lb_ckpt, k_last = eta.clone(), lb.clone(), k + 1

            improved = lb > best_l
            best_x[improved], best_l[improved] = xb[improved], lb[improved]
    return best_x.detach()


# ─────────────────────────────── Square (black-box) ───────────────────────────────

def _square_p(p_init: float, it: int, n_queries: int) -> float:
    it = int(it / n_queries * 10000)
    for bound, div in ((10, 1), (50, 2), (200, 4), (500, 8), (1000, 16), (2000, 32),
                       (4000, 64), (6000, 128), (8000, 256)):
        if it <= bound:
            return p_init / div
    return p_init / 512


@torch.no_grad()
def generate_square_adversarial(model: torch.nn.Module,
                                images: torch.Tensor,
                                labels: Optional[torch.Tensor] = None,
                                masks: Optional[torch.Tensor] = None,
                                epsilon: float = DEFAULT_CONFIG["epsilon_test"],
                                n_queries: int = 5000,
                                p_init: float = 0.05,
                                mode: str = DEFAULT_CONFIG["mode"],
                                objective: str = "legacy",
                                top_k: int = DEFAULT_CONFIG["top_k_patch"]) -> torch.Tensor:
    """
    Square Attack, L_inf (Andriushchenko et al., 2020). Gradient-free; used as a
    gradient-masking check. Maximizes the same per-sample objective as the white-box attacks.
    """
    x_orig = images.clone().detach()
    bs, c, h, w = x_orig.shape
    dev = x_orig.device
    obj = lambda x: attack_objective(model(x), labels, masks, objective, mode, top_k)  # noqa: E731

    with _ModeGuard(model):
        stripes = epsilon * torch.randint(0, 2, (bs, c, 1, w), device=dev).float().mul_(2).sub_(1)
        delta = stripes.expand(bs, c, h, w).clone()
        l_best = obj(torch.clamp(x_orig + delta, 0.0, 1.0))
        rows = torch.arange(h, device=dev).view(1, h, 1)
        cols = torch.arange(w, device=dev).view(1, 1, w)
        for i in range(1, n_queries):
            p = _square_p(p_init, i, n_queries)
            s = int(min(max(round(math.sqrt(p * h * w)), 1), h - 1))
            r0 = torch.randint(0, h - s + 1, (bs, 1, 1), device=dev)
            c0 = torch.randint(0, w - s + 1, (bs, 1, 1), device=dev)
            win = ((rows >= r0) & (rows < r0 + s) & (cols >= c0) & (cols < c0 + s)).unsqueeze(1)
            vals = epsilon * torch.randint(0, 2, (bs, c, 1, 1), device=dev).float().mul_(2).sub_(1)
            cand = torch.where(win, vals.expand(bs, c, h, w), delta)
            l_new = obj(torch.clamp(x_orig + cand, 0.0, 1.0))
            better = l_new > l_best
            delta[better] = cand[better]
            l_best = torch.where(better, l_new, l_best)
    return torch.clamp(x_orig + delta, 0.0, 1.0).detach()


# ─────────────────────────────── MIM / AE-SAGA ───────────────────────────────

def generate_mim_adversarial(model: torch.nn.Module,
                             images: torch.Tensor,
                             labels: Optional[torch.Tensor] = None,
                             masks: Optional[torch.Tensor] = None,
                             epsilon: float = DEFAULT_CONFIG["epsilon_test"],
                             steps: int = DEFAULT_CONFIG["step_test"],
                             decay: float = 0.5,
                             mode: str = DEFAULT_CONFIG["mode"],
                             objective: str = "legacy",
                             top_k: int = DEFAULT_CONFIG["top_k_patch"]) -> torch.Tensor:
    """Momentum Iterative Method (MIM)."""
    step_size = epsilon / max(steps, 1)
    x_orig = images.clone().detach()
    x_adv = x_orig.clone()
    velocity = torch.zeros_like(images)
    with _ModeGuard(model):
        for _ in range(steps):
            _, grad = _loss_and_grad(model, x_adv, labels, masks, mode, objective, top_k)
            l1 = grad.abs().flatten(1).sum(1).view(-1, 1, 1, 1) + 1e-12
            velocity = decay * velocity + grad / l1
            x_adv = project_linf(x_adv + step_size * velocity.sign(), x_orig, epsilon).detach()
    return x_adv


def generate_ae_saga_adversarial(models: List[torch.nn.Module],
                                 images: torch.Tensor,
                                 labels: Optional[torch.Tensor] = None,
                                 masks: Optional[torch.Tensor] = None,
                                 epsilon: float = DEFAULT_CONFIG["epsilon_test"],
                                 steps: int = DEFAULT_CONFIG["step_test"],
                                 decay: float = 0.5,
                                 mode: str = DEFAULT_CONFIG["mode"],
                                 objective: str = "legacy",
                                 top_k: int = DEFAULT_CONFIG["top_k_patch"],
                                 weights: Optional[List[float]] = None) -> torch.Tensor:
    """
    Momentum attack on a (weighted) average of the experts' objectives. With `weights`
    set to a defender's mixed strategy p*, this is the expectation-over-strategy attacker.
    """
    x_orig = images.clone().detach()
    x_adv = x_orig.clone()
    velocity = torch.zeros_like(images)
    step_size = epsilon / max(steps, 1)
    weights = weights or [1.0 / len(models)] * len(models)
    with _ModeGuard(list(models)):
        for _ in range(steps):
            x = x_adv.clone().requires_grad_(True)
            total = 0.0
            for m, wgt in zip(models, weights):
                if wgt > 0:
                    total = total + wgt * attack_objective(m(x), labels, masks, objective, mode, top_k).sum()
            grad, = torch.autograd.grad(total, x)
            l1 = grad.abs().flatten(1).sum(1).view(-1, 1, 1, 1) + 1e-12
            velocity = decay * velocity + grad / l1
            x_adv = project_linf(x_adv + step_size * velocity.sign(), x_orig, epsilon).detach()
    return x_adv
