"""
Loss Functions for Adversarial Training
=======================================
Multi-task TRADES (Zhang et al., 2019) in the DM-Improves-AT recipe (Wang et al., 2023),
extended to dense anomaly detection:

    L = L_clean + beta * L_robust + alpha * R_attn

    L_clean  = w_img * SmoothCE(z(x), y) + wBCE(s(x), m)
    L_robust = lambda_img   * KL( softmax z(x)       || softmax z(x_adv) )
             + lambda_patch * mean_j KL( Bern(sig s_j(x)) || Bern(sig s_j(x_adv)) )
             + lambda_score * KL( Bern(sig S(x))     || Bern(sig S(x_adv)) ),   S = mean top-k patch logits
    R_attn   = attention-degree regularizer (PatchGuard), on the clean forward (and optionally x_adv)

Optional detection terms on the attacked outputs (off by default, see detection_terms):
    + rank_weight    * mean_{i normal, j anomalous} softplus(S(x_i_adv) - S(x_j_adv) + margin)
    + adv_bce_weight * wBCE(s(x_adv), m)
The ranking term needs normal and pseudo-anomalous images in one batch; train_epoch then
runs one joint batch instead of two half-weighted branches (same average loss, 2x memory).

x_adv comes from the inner maximization selected by `inner_obj`:
    kl         : maximize the same (lambda-weighted) robust term (standard TRADES)
    threat     : maximize the evaluation threat (detection + flip objectives)
    kl+threat  : both, with per-sample L1-normalized gradients so neither dominates

Like TRADES / DM-AT, the clean distribution is NOT detached in the outer robust term
by default (`detach_clean_target=False`); the inner maximization always uses a fixed
clean reference.

The inner maximization runs in eval mode by default (`inner_train_mode=False`, as in
TRADES), so discriminator dropout does not add noise to the attack. The outer losses
use the caller's mode (train). `patchguard_loss` keeps PatchGuard's train-mode attack.
"""

from typing import Optional, Tuple
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from configs.default_config import DEFAULT_CONFIG
from attacks.attack_utils import project_linf as _project_linf
from attacks.attack_suite import attack_objective, generate_pgd_adversarial, generate_apgd_adversarial, _ModeGuard


class SmoothCrossEntropyLoss(nn.Module):
    """Cross-entropy with label smoothing (as in DM-Improves-AT)."""
    def __init__(self, smoothing: float = 0.1, label_smoothing: Optional[float] = None, reduction: str = 'mean'):
        super().__init__()
        if label_smoothing is not None:
            smoothing = label_smoothing
        self.smoothing = smoothing
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        n_classes = logits.size(-1)
        log_prob = F.log_softmax(logits, dim=-1)
        target_one_hot = F.one_hot(target, num_classes=n_classes).float() if target.dim() == 1 else target.float()
        smooth_target = (1.0 - self.smoothing) * target_one_hot + (self.smoothing / n_classes)
        loss = -(smooth_target * log_prob).sum(dim=-1)
        if self.reduction == 'mean':
            return loss.mean()
        if self.reduction == 'sum':
            return loss.sum()
        return loss


class PatchAnomalyLoss(nn.Module):
    """Positive-weighted BCE over patch logits, averaged over patches and batch."""
    def __init__(self, pos_weight: float = DEFAULT_CONFIG["pos_weight"]):
        super().__init__()
        self.pos_weight = float(pos_weight)

    def forward(self, patch_scores: torch.Tensor, patch_masks: torch.Tensor) -> torch.Tensor:
        pos_w = None
        if self.pos_weight != 1.0:
            pos_w = torch.tensor([self.pos_weight], device=patch_scores.device, dtype=torch.float32)
        return F.binary_cross_entropy_with_logits(patch_scores.float(), patch_masks.float(),
                                                  pos_weight=pos_w, reduction='none').mean()


def track_bn_stats(model: nn.Module, track_stats: bool = True):
    """Freeze/unfreeze BN running statistics during the inner maximization (DM-Improves-AT)."""
    for module in model.modules():
        if isinstance(module, (nn.BatchNorm2d, nn.BatchNorm1d)):
            module.track_running_stats = track_stats


def _unpack_outputs(out, mode: str = "both"):
    if isinstance(out, tuple):
        return out[0], out[1]
    if mode == "image":
        return out, None
    return None, out


def bernoulli_kl_logits(s_ref: torch.Tensor, s_other: torch.Tensor) -> torch.Tensor:
    """Elementwise KL(Bern(sigmoid(s_ref)) || Bern(sigmoid(s_other))), exact and stable in logit space.
    Exactly zero when s_other == s_ref; no clamping needed."""
    s_ref, s_other = s_ref.float(), s_other.float()
    q = torch.sigmoid(s_ref)
    kl = (q * (F.logsigmoid(s_ref) - F.logsigmoid(s_other))
          + (1.0 - q) * (F.logsigmoid(-s_ref) - F.logsigmoid(-s_other)))
    return kl.clamp_min(0.0)  # removes ~1e-8 float rounding below zero for saturated logits


def topk_score(scores: torch.Tensor, k: int) -> torch.Tensor:
    """Image anomaly score S = mean of the top-k patch logits (the evaluated detection score)."""
    return scores.float().topk(min(k, scores.size(1)), dim=1).values.mean(1)


def detection_rank_loss(scores: torch.Tensor, y: Optional[torch.Tensor], top_k: int,
                        margin: float = 1.0) -> Optional[torch.Tensor]:
    """
    Pairwise logistic AUROC surrogate on the detection score S = mean top-k patch logits:
        mean over (normal i, anomalous j) of softplus(S_i - S_j + margin).
    It works on raw logits, so a normal image pushed from S=-10 to S=-3 is penalized in
    proportion to how close it gets to the anomalous scores, not by sigmoid(S) (which is ~0
    on both sides). Needs both labels in the batch; returns None otherwise.
    """
    if y is None or scores is None:
        return None
    y = y.view(-1)
    s = topk_score(scores, top_k)
    s_n, s_a = s[y == 0], s[y == 1]
    if s_n.numel() == 0 or s_a.numel() == 0:
        return None
    return F.softplus(s_n.view(-1, 1) - s_a.view(1, -1) + margin).mean()


@torch.no_grad()
def pair_auroc(scores: torch.Tensor, y: Optional[torch.Tensor], top_k: int) -> Optional[float]:
    """Batch AUROC of the detection score (fraction of correctly ordered normal/anomalous pairs)."""
    if y is None or scores is None:
        return None
    y = y.view(-1)
    s = topk_score(scores, top_k)
    s_n, s_a = s[y == 0], s[y == 1]
    if s_n.numel() == 0 or s_a.numel() == 0:
        return None
    d = s_a.view(1, -1) - s_n.view(-1, 1)
    return float(((d > 0).float() + 0.5 * (d == 0).float()).mean().item())


def detection_terms(scores_clean, scores_adv, y, masks, top_k: int, rank_weight: float, rank_margin: float,
                    adv_bce_weight: float, criterion_patch_bce) -> Tuple[torch.Tensor, dict]:
    """
    Weighted terms on the ATTACKED outputs, shared by trades_loss and ramp_loss:
      rank_weight    * detection_rank_loss(s(x_adv))   (needs a joint normal + anomalous batch)
      adv_bce_weight * wBCE(s(x_adv), m)               (PatchGuard-style adversarial BCE)
    Also returns batch pair AUROCs (clean and under the training attack) as diagnostics.
    """
    total, met = 0.0, {}
    if rank_weight:
        rank = detection_rank_loss(scores_adv, y, top_k, rank_margin)
        if rank is None:
            raise ValueError("rank_weight > 0 needs normal and anomalous samples in the same batch "
                             "(train_epoch builds a joint batch when rank_weight > 0)")
        total = total + rank_weight * rank
        met["rank_loss"] = float(rank.item())
    if adv_bce_weight and scores_adv is not None and masks is not None:
        adv_bce = criterion_patch_bce(scores_adv, masks)
        total = total + adv_bce_weight * adv_bce
        met["adv_bce"] = float(adv_bce.item())
    for name, s in (("clean_pair_auroc", scores_clean), ("adv_pair_auroc", scores_adv)):
        a = pair_auroc(s.detach() if s is not None else None, y, top_k)
        if a is not None:
            met[name] = a
    return total, met


def robust_terms(logits_ref, scores_ref, logits_adv, scores_adv, top_k: int):
    """Unweighted robust terms (scalars): image KL (batchmean), mean patch KL, top-k score KL."""
    terms = {}
    if logits_ref is not None and logits_adv is not None:
        terms["img"] = F.kl_div(F.log_softmax(logits_adv.float(), -1), F.softmax(logits_ref.float(), -1),
                                reduction="batchmean")
    if scores_ref is not None and scores_adv is not None:
        terms["patch"] = bernoulli_kl_logits(scores_ref, scores_adv).mean()
        # Top-k aggregate score KL + Top-k worst patch KL (prevents 256-patch dilution)
        score_kl = bernoulli_kl_logits(topk_score(scores_ref, top_k), topk_score(scores_adv, top_k)).mean()
        patch_kl_topk = bernoulli_kl_logits(scores_ref, scores_adv).topk(min(top_k, scores_ref.size(1)), dim=1).values.mean()
        terms["score"] = score_kl + patch_kl_topk
    return terms


def weighted_robust(terms: dict, lambda_img: float, lambda_patch: float, lambda_score: float):
    total = 0.0
    for key, lam in (("img", lambda_img), ("patch", lambda_patch), ("score", lambda_score)):
        if lam and key in terms:
            total = total + lam * terms[key]
    return total


def _per_sample_l1_normalize(g: torch.Tensor) -> torch.Tensor:
    return g / (g.abs().flatten(1).sum(1).view(-1, 1, 1, 1) + 1e-20)


def _smoothed_label_kl_to_uniform(smoothing: float, n_classes: int = 2) -> float:
    """KL(y_tilde || uniform): what KL_img equals when an attack drives the head to 50/50."""
    hi = 1.0 - smoothing + smoothing / n_classes
    lo = smoothing / n_classes
    return hi * math.log(hi * n_classes) + (n_classes - 1) * lo * math.log(lo * n_classes)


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
                reg_alpha: float = DEFAULT_CONFIG["reg_alpha"],
                reg_type: str = DEFAULT_CONFIG["reg_type"],
                reg_on_adv: bool = DEFAULT_CONFIG["reg_on_adv"],
                inner_obj: str = DEFAULT_CONFIG["inner_obj"],
                lambda_img: float = DEFAULT_CONFIG["lambda_img"],
                lambda_patch: float = DEFAULT_CONFIG["lambda_patch"],
                lambda_score: float = DEFAULT_CONFIG["lambda_score"],
                img_clean_weight: float = DEFAULT_CONFIG["img_clean_weight"],
                detach_clean_target: bool = DEFAULT_CONFIG["detach_clean_target"],
                inner_train_mode: bool = DEFAULT_CONFIG["inner_train_mode"],
                rank_weight: float = DEFAULT_CONFIG["rank_weight"],
                rank_margin: float = DEFAULT_CONFIG["rank_margin"],
                adv_bce_weight: float = DEFAULT_CONFIG["adv_bce_weight"],
                top_k: int = DEFAULT_CONFIG["top_k_patch"]) -> Tuple[torch.Tensor, dict]:
    """Multi-task TRADES loss (see module docstring). Returns (loss, metrics)."""
    criterion_ce = SmoothCrossEntropyLoss(smoothing=label_smoothing) if label_smoothing > 0 else nn.CrossEntropyLoss()
    criterion_patch_bce = PatchAnomalyLoss(pos_weight=pos_weight)
    valid_objs = ("kl", "threat", "kl+threat", "detection", "kl+detection")
    if inner_obj not in valid_objs:
        raise ValueError(f"Unknown inner_obj '{inner_obj}', valid are: {valid_objs}")

    was_training = model.training
    model.train(inner_train_mode)
    track_bn_stats(model, False)
    x_orig = x_natural.clone().detach()
    x_adv = torch.clamp(x_orig + torch.empty_like(x_orig).uniform_(-epsilon, epsilon), 0.0, 1.0).detach()

    # Fixed clean reference for the inner maximization (FP32)
    with torch.no_grad(), torch.amp.autocast(device_type="cuda", enabled=False):
        ref_logits, ref_scores = _unpack_outputs(model(x_orig.float()), mode)

    # ─── Inner maximization ───
    if perturb_steps > 0:
        for _ in range(perturb_steps):
            x_adv.requires_grad_(True)
            with torch.amp.autocast(device_type="cuda", enabled=False):
                out = model(x_adv.float())
                la, sa = _unpack_outputs(out, mode)
                kl = None
                if inner_obj in ("kl", "kl+threat", "kl+detection"):
                    kl = weighted_robust(robust_terms(ref_logits, ref_scores, la, sa, top_k),
                                         lambda_img, lambda_patch, lambda_score)
                thr_det = None
                thr_flip = None
                if inner_obj in ("detection", "kl+detection"):
                    thr_det = attack_objective(out, y, masks, "detection", mode, top_k).sum()
                elif inner_obj in ("threat", "kl+threat"):
                    thr_det = attack_objective(out, y, masks, "detection", mode, top_k).sum()
                    thr_flip = attack_objective(out, y, masks, "flip", mode, top_k).sum()

            if inner_obj == "kl":
                grad, = torch.autograd.grad(kl, x_adv)
            elif inner_obj == "detection":
                grad, = torch.autograd.grad(thr_det, x_adv)
            elif inner_obj == "kl+detection":
                g_kl, = torch.autograd.grad(kl, x_adv, retain_graph=True)
                g_det, = torch.autograd.grad(thr_det, x_adv)
                grad = _per_sample_l1_normalize(g_kl) + _per_sample_l1_normalize(g_det)
            elif inner_obj == "threat":
                g_det, = torch.autograd.grad(thr_det, x_adv, retain_graph=True)
                g_flip, = torch.autograd.grad(thr_flip, x_adv)
                grad = _per_sample_l1_normalize(g_det) + _per_sample_l1_normalize(g_flip)
            else:  # "kl+threat"
                g_kl, = torch.autograd.grad(kl, x_adv, retain_graph=True)
                g_det, = torch.autograd.grad(thr_det, x_adv, retain_graph=True)
                g_flip, = torch.autograd.grad(thr_flip, x_adv)
                grad = _per_sample_l1_normalize(g_kl) + 0.5 * _per_sample_l1_normalize(g_det) + 0.5 * _per_sample_l1_normalize(g_flip)

            x_adv = _project_linf(x_adv.detach() + step_size * torch.sign(grad.detach()), x_orig, epsilon).detach()

    track_bn_stats(model, True)
    model.train(was_training)

    # ─── Outer minimization ───
    supports_reg = hasattr(model, "get_attention_regularization_loss") and getattr(model, "supports_attention_reg", True)
    use_reg = bool(use_reg and supports_reg)
    logits_clean, scores_clean = _unpack_outputs(model(x_natural, use_reg=True) if use_reg else model(x_natural), mode)
    reg_loss = None
    if use_reg:
        # Read the cached attention maps BEFORE the adversarial forward overwrites them.
        reg_loss = model.get_attention_regularization_loss(reg_type=reg_type)
        if not (isinstance(reg_loss, torch.Tensor) and reg_loss.requires_grad):
            raise RuntimeError("Attention regularizer is enabled but produced no gradient")
    track_bn_stats(model, False)
    adv_reg = use_reg and reg_on_adv
    logits_adv, scores_adv = _unpack_outputs(model(x_adv, use_reg=True) if adv_reg else model(x_adv), mode)
    if adv_reg:
        reg_loss = reg_loss + model.get_attention_regularization_loss(reg_type=reg_type)
    track_bn_stats(model, True)

    head_ce = criterion_ce(logits_clean.float(), y) if (logits_clean is not None and y is not None) else None
    patch_bce = criterion_patch_bce(scores_clean, masks) if (scores_clean is not None and masks is not None) else None
    loss_clean = 0.0
    if head_ce is not None and img_clean_weight:
        loss_clean = loss_clean + img_clean_weight * head_ce
    if patch_bce is not None:
        loss_clean = loss_clean + patch_bce

    lc_t = logits_clean.detach() if (detach_clean_target and logits_clean is not None) else logits_clean
    sc_t = scores_clean.detach() if (detach_clean_target and scores_clean is not None) else scores_clean
    terms = robust_terms(lc_t, sc_t, logits_adv, scores_adv, top_k)
    loss_robust = weighted_robust(terms, lambda_img, lambda_patch, lambda_score)

    det_loss, det_met = detection_terms(scores_clean, scores_adv, y, masks, top_k, rank_weight, rank_margin,
                                        adv_bce_weight, criterion_patch_bce)

    loss_total = loss_clean + beta * loss_robust + det_loss
    if reg_loss is not None:
        loss_total = loss_total + reg_alpha * reg_loss

    f = lambda v: float(v.item()) if isinstance(v, torch.Tensor) else float(v)  # noqa: E731
    metrics = {
        "loss_total": f(loss_total),
        "clean_loss": f(loss_clean),
        "robust_loss": f(loss_robust),
        "reg_loss": f(reg_loss) if reg_loss is not None else 0.0,
        "head_ce": f(head_ce) if head_ce is not None else 0.0,
        "patch_bce": f(patch_bce) if patch_bce is not None else 0.0,
        "robust_img": f(terms.get("img", 0.0)),
        "robust_patch": f(terms.get("patch", 0.0)),
        "robust_score": f(terms.get("score", 0.0)),
        **det_met,
    }
    # Collapse indicators: adversarial outputs no longer depend on the input (anomalous samples
    # when the batch mixes labels; the whole batch otherwise, as in the per-branch runs)
    if scores_adv is not None:
        sel = (y.view(-1) == 1) if (y is not None and int((y == 1).sum()) > 1) else slice(None)
        metrics["adv_maxlogit_std"] = f(scores_adv.detach().float()[sel].max(1).values.std())
    if "img" in terms:
        metrics["img_kl_gap_to_uniform"] = abs(metrics["robust_img"] - _smoothed_label_kl_to_uniform(label_smoothing))
    return loss_total, metrics


def inner_gradient_diagnostics(model: nn.Module, x: torch.Tensor, y, masks, epsilon: float,
                               mode: str = "both", top_k: int = DEFAULT_CONFIG["top_k_patch"]) -> dict:
    """Median per-sample L1 norm of each inner-objective term's input gradient at a random start.
    Reveals which term actually drives the attack direction."""
    was_training = model.training
    model.train()
    with torch.no_grad():
        ref_l, ref_s = _unpack_outputs(model(x), mode)
    xa = torch.clamp(x + torch.empty_like(x).uniform_(-epsilon, epsilon), 0, 1).requires_grad_(True)
    out = model(xa)
    la, sa = _unpack_outputs(out, mode)
    terms = robust_terms(ref_l, ref_s, la, sa, top_k)
    terms["detection"] = attack_objective(out, y, masks, "detection", mode, top_k).sum()
    terms["flip"] = attack_objective(out, y, masks, "flip", mode, top_k).sum()
    terms["threat"] = terms["detection"] + terms["flip"]
    res = {}
    keys = list(terms)
    for i, k in enumerate(keys):
        g, = torch.autograd.grad(terms[k], xa, retain_graph=i < len(keys) - 1)
        res[f"gradL1_{k}"] = float(g.abs().flatten(1).sum(1).median())
    model.train(was_training)
    return res


def patchguard_loss(model: nn.Module,
                    x: torch.Tensor,
                    masks: torch.Tensor,
                    epsilon: float = DEFAULT_CONFIG["epsilon_train"],
                    steps: int = DEFAULT_CONFIG["step_train"],
                    adv_train: bool = True,
                    use_reg: bool = True,
                    reg_type: str = "kl_uniform",
                    reg_alpha: float = 1.0) -> Tuple[torch.Tensor, dict]:
    """
    PatchGuard training objective (rohban-lab/PatchGuard train_model.py) for baseline B2/B3:
    sum over {x, x_adv} of [ sum_j BCE(s_j, m_j) averaged over the batch + alpha * R_attn ],
    with x_adv from PGD on the flip objective (alpha = 2.5 eps / T, no random start,
    model left in train mode, as in their code).
    """
    imgs = [x]
    if adv_train and steps > 0:
        imgs.append(generate_pgd_adversarial(model, x, None, masks, epsilon=epsilon, steps=steps,
                                             step_size=2.5 * epsilon / steps, mode="both", random_start=False,
                                             objective="flip", keep_mode=True))
    supports_reg = hasattr(model, "get_attention_regularization_loss") and getattr(model, "supports_attention_reg", True)
    use_reg = bool(use_reg and supports_reg)
    total, bce_sum, reg_sum = 0.0, 0.0, 0.0
    for im in imgs:
        _, s = _unpack_outputs(model(im, use_reg=True) if use_reg else model(im), "both")
        bce = F.binary_cross_entropy_with_logits(s.float(), masks.float(), reduction="none").sum(1).mean()
        total = total + bce
        bce_sum += float(bce.item())
        if use_reg:
            r = model.get_attention_regularization_loss(reg_type=reg_type)
            total = total + reg_alpha * r
            reg_sum += float(r.item())
    return total, {"loss_total": float(total.item()), "clean_loss": bce_sum, "robust_loss": 0.0, "reg_loss": reg_sum}


class UnifiedLoss(nn.Module):
    """Clean supervised loss: image CE and/or patch BCE (used by the plain PGD-AT trainer)."""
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


def ramp_loss(model: nn.Module,
              x_natural: torch.Tensor,
              y: Optional[torch.Tensor] = None,
              masks: Optional[torch.Tensor] = None,
              source_norm: str = "linf",
              target_norm: str = "l1",
              epsilon_source: float = 8.0 / 255.0,
              epsilon_target: float = 255.0,
              step_train: int = DEFAULT_CONFIG["step_train"],
              beta: float = 6.0,
              lambda_lp: float = 1.5,
              inner_obj: str = "ce",
              attack_method: str = "pgd",
              label_smoothing: float = DEFAULT_CONFIG["ls"],
              pos_weight: float = DEFAULT_CONFIG["pos_weight"],
              mode: str = DEFAULT_CONFIG["mode"],
              use_reg: bool = DEFAULT_CONFIG["use_attention_reg"],
              reg_alpha: float = DEFAULT_CONFIG["reg_alpha"],
              reg_type: str = DEFAULT_CONFIG["reg_type"],
              lambda_img: float = 1.0,
              lambda_patch: float = 1.0,
              lambda_score: float = 1.0,
              img_clean_weight: float = DEFAULT_CONFIG["img_clean_weight"],
              detach_clean_target: bool = DEFAULT_CONFIG["detach_clean_target"],
              inner_train_mode: bool = DEFAULT_CONFIG["inner_train_mode"],
              rank_weight: float = DEFAULT_CONFIG["rank_weight"],
              rank_margin: float = DEFAULT_CONFIG["rank_margin"],
              adv_bce_weight: float = DEFAULT_CONFIG["adv_bce_weight"],
              top_k: int = DEFAULT_CONFIG["top_k_patch"]) -> Tuple[torch.Tensor, dict]:
    """
    Multi-Task RAMP Loss (Jiang & Singh, NeurIPS 2023) adapted for dense anomaly detection:

        L = L_natural + beta * L_robust(x_best, x) + lambda_lp * L_LP(x_target, x_source) + alpha * R_attn

    1. Inner multi-norm generation: computes adversarial attacks under source_norm (e.g. Linf)
       and target_norm (e.g. L1; sparse SLIDE steps + exact L1 projection). Eval mode unless
       inner_train_mode (APGD always runs in eval mode).
    2. Worst-case selection (max strategy): selects x_best = argmax_{p} L_indiv(x_p) per sample.
    3. Natural loss: clean image CE + patch BCE.
    4. Robust loss: TRADES KL on worst-case x_best (image KL + Bernoulli patch KL).
    5. Logit pairing: aligns target norm logits with source norm predictions on source-correct samples.
    6. Attention regularization: caches attention maps on clean forward for ViT backbones (DINO).
    7. Optional detection terms on x_best (see detection_terms): ranking loss and adversarial BCE.
    """
    criterion_ce = SmoothCrossEntropyLoss(smoothing=label_smoothing) if label_smoothing > 0 else nn.CrossEntropyLoss()
    criterion_patch_bce = PatchAnomalyLoss(pos_weight=pos_weight)

    # ─── Inner Adversarial Generation (Source & Target Norms) ───
    if step_train > 0:
        if attack_method.lower() == "apgd":
            x_adv_s = generate_apgd_adversarial(
                model, x_natural, y, masks, epsilon=epsilon_source, n_iter=step_train,
                norm=source_norm, mode=mode, objective=inner_obj, top_k=top_k
            )
            x_adv_t = generate_apgd_adversarial(
                model, x_natural, y, masks, epsilon=epsilon_target, n_iter=step_train,
                norm=target_norm, mode=mode, objective=inner_obj, top_k=top_k
            )
        else:
            x_adv_s = generate_pgd_adversarial(
                model, x_natural, y, masks, epsilon=epsilon_source, steps=step_train,
                norm=source_norm, mode=mode, objective=inner_obj, top_k=top_k, keep_mode=inner_train_mode
            )
            x_adv_t = generate_pgd_adversarial(
                model, x_natural, y, masks, epsilon=epsilon_target, steps=step_train,
                norm=target_norm, mode=mode, objective=inner_obj, top_k=top_k, keep_mode=inner_train_mode
            )
    else:
        x_adv_s = x_natural.clone()
        x_adv_t = x_natural.clone()

    # ─── Worst-Case Perturbation Selection (Max-Loss Strategy, same mode as the attacks) ───
    with torch.no_grad(), _ModeGuard(model, keep_mode=inner_train_mode):
        loss_s = attack_objective(model(x_adv_s), y, masks, objective=inner_obj, mode=mode, top_k=top_k)
        loss_t = attack_objective(model(x_adv_t), y, masks, objective=inner_obj, mode=mode, top_k=top_k)
        use_target = (loss_t >= loss_s).view(-1, 1, 1, 1)
        x_adv_best = torch.where(use_target, x_adv_t, x_adv_s)

    # ─── Clean Forward & Attention Regularization ───
    supports_reg = hasattr(model, "get_attention_regularization_loss") and getattr(model, "supports_attention_reg", True)
    use_reg = bool(use_reg and supports_reg)
    logits_clean, scores_clean = _unpack_outputs(model(x_natural, use_reg=True) if use_reg else model(x_natural), mode)
    reg_loss = None
    if use_reg:
        reg_loss = model.get_attention_regularization_loss(reg_type=reg_type)
        if not (isinstance(reg_loss, torch.Tensor) and reg_loss.requires_grad):
            raise RuntimeError("Attention regularizer is enabled but produced no gradient")

    # Natural / Clean Supervised Loss
    head_ce = criterion_ce(logits_clean.float(), y) if (logits_clean is not None and y is not None) else None
    patch_bce = criterion_patch_bce(scores_clean, masks) if (scores_clean is not None and masks is not None) else None
    loss_clean = 0.0
    if head_ce is not None and img_clean_weight:
        loss_clean = loss_clean + img_clean_weight * head_ce
    if patch_bce is not None:
        loss_clean = loss_clean + patch_bce

    # ─── Robust Loss (TRADES-style on Worst-Case Perturbation) ───
    logits_best, scores_best = _unpack_outputs(model(x_adv_best), mode)
    lc_t = logits_clean.detach() if (detach_clean_target and logits_clean is not None) else logits_clean
    sc_t = scores_clean.detach() if (detach_clean_target and scores_clean is not None) else scores_clean
    terms_rob = robust_terms(lc_t, sc_t, logits_best, scores_best, top_k)
    loss_robust = weighted_robust(terms_rob, lambda_img, lambda_patch, lambda_score)

    # ─── Multi-Task Logit Pairing Loss on Source-Correct Samples ───
    logits_s, scores_s = _unpack_outputs(model(x_adv_s), mode)
    logits_t, scores_t = _unpack_outputs(model(x_adv_t), mode)

    loss_lp = 0.0
    lp_img = 0.0
    lp_patch = 0.0
    n_correct = 0

    if logits_s is not None and y is not None:
        source_correct = (logits_s.argmax(dim=-1) == y).detach()
        n_correct = int(source_correct.sum().item())
    else:
        source_correct = torch.ones(x_natural.size(0), dtype=torch.bool, device=x_natural.device)
        n_correct = x_natural.size(0)

    if n_correct > 0:
        if logits_s is not None and logits_t is not None and lambda_img > 0:
            s_sel = logits_s[source_correct].float()
            t_sel = logits_t[source_correct].float()
            # PyTorch KLDivLoss: input=log_prob, target=prob -> D_KL(source || target)
            lp_img = F.kl_div(F.log_softmax(t_sel + 1e-12, dim=-1),
                              F.softmax(s_sel.detach(), dim=-1),
                              reduction="batchmean")
            loss_lp = loss_lp + lambda_img * lp_img
        if scores_s is not None and scores_t is not None and lambda_patch > 0:
            ps_sel = scores_s[source_correct].float()
            pt_sel = scores_t[source_correct].float()
            lp_patch = bernoulli_kl_logits(ps_sel.detach(), pt_sel).mean()
            loss_lp = loss_lp + lambda_patch * lp_patch

    # ─── Detection terms on the worst-case perturbation ───
    det_loss, det_met = detection_terms(scores_clean, scores_best, y, masks, top_k, rank_weight, rank_margin,
                                        adv_bce_weight, criterion_patch_bce)

    # ─── Total RAMP Objective ───
    loss_total = loss_clean + beta * loss_robust + det_loss
    if isinstance(loss_lp, torch.Tensor) and lambda_lp > 0:
        loss_total = loss_total + lambda_lp * loss_lp
    if reg_loss is not None:
        loss_total = loss_total + reg_alpha * reg_loss

    f = lambda v: float(v.item()) if isinstance(v, torch.Tensor) else float(v)  # noqa: E731
    metrics = {
        "loss_total": f(loss_total),
        "clean_loss": f(loss_clean),
        "robust_loss": f(loss_robust),
        "lp_loss": f(loss_lp) if isinstance(loss_lp, torch.Tensor) else float(loss_lp),
        "reg_loss": f(reg_loss) if reg_loss is not None else 0.0,
        "head_ce": f(head_ce) if head_ce is not None else 0.0,
        "patch_bce": f(patch_bce) if patch_bce is not None else 0.0,
        "robust_img": f(terms_rob.get("img", 0.0)),
        "robust_patch": f(terms_rob.get("patch", 0.0)),
        "robust_score": f(terms_rob.get("score", 0.0)),
        "lp_img": f(lp_img) if isinstance(lp_img, torch.Tensor) else float(lp_img),
        "lp_patch": f(lp_patch) if isinstance(lp_patch, torch.Tensor) else float(lp_patch),
        "n_source_correct": n_correct,
        "target_norm_chosen_frac": float(use_target.float().mean().item()),
        **det_met,
    }
    return loss_total, metrics

