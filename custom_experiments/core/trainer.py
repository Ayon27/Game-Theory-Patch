import os
import sys
import copy
import random
import numpy as np
import torch
import torch.optim as optim
from tqdm import tqdm

# Add patchguard to path
_workspace = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_patchguard_dir = os.path.join(_workspace, "patchguard")
if _patchguard_dir not in sys.path:
    sys.path.append(_patchguard_dir)

from patchguard import PatchGuard
from utils import get_dataloader, save_model, log_loss, patchify, label_patch
from loss import Loss
from pseudo_anomaly import AnomalyGenerator

from defenses.trades import trades_branch_loss
from defenses.ramp import ramp_branch_loss, gp_model_fusion
from config import get_ckpt_dir, log

class PatchGuardModelArgs:
    """Default hyperparameter arguments for PatchGuard architecture."""
    def __init__(self, image_size=224, hf_path='vit_small_patch14_dinov2.lvd142m'):
        self.image_size = image_size
        self.hf_path = hf_path
        self.feature_layers = [12]
        self.reg_layers = [6, 9, 12]
        self.hidden_dim = 2048
        self.dsc_layers = 1
        self.dsc_heads = 4


def set_seed(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train_step_clean(model, anomaly_generator, train_loader, optimizer, criterion, use_reg, device, use_tqdm=True):
    model.train()
    total_sample = 0
    total_loss = 0.0

    it = tqdm(train_loader, disable=not use_tqdm, desc="Clean Training")
    for batch in it:
        # 1. Normal branch
        normal_images = batch[0].to(device)
        normal_masks = torch.zeros(normal_images.shape[0], model.num_patches, device=device)
        features_norm, attn_norm = model.feature_extractor(normal_images, use_reg)
        scores_norm = model.discriminator(features_norm)
        loss_norm = criterion(scores_norm, normal_masks, attn_norm)

        # 2. Pseudo-anomalous branch
        images = batch[0].clone()
        foreground_masks = batch[3]
        augmented_images, augmented_masks = anomaly_generator(images, foreground_masks)
        augmented_masks = label_patch(patchify(augmented_masks, model.patch_size))
        augmented_images, augmented_masks = augmented_images.to(device), augmented_masks.to(device)

        features_anom, attn_anom = model.feature_extractor(augmented_images, use_reg)
        scores_anom = model.discriminator(features_anom)
        loss_anom = criterion(scores_anom, augmented_masks, attn_anom)

        loss = loss_norm + loss_anom
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        bs = images.shape[0]
        total_sample += bs
        total_loss += loss.item() * bs

    return total_loss / max(total_sample, 1)


def train_step_trades(model, anomaly_generator, train_loader, optimizer, criterion, use_reg,
                      device, beta, step_train, eps_train, generator, norm="linf", use_tqdm=True):
    model.train()
    total_sample = 0
    total_loss = 0.0
    totals = {"natural": 0.0, "kl": 0.0, "reg_adv": 0.0}

    it = tqdm(train_loader, disable=not use_tqdm, desc=f"TRADES ({norm.upper()}) Training")
    for batch in it:
        # 1. Normal branch
        normal_images = batch[0].to(device)
        normal_masks = torch.zeros(normal_images.shape[0], model.num_patches, device=device)
        loss_norm, stats_norm = trades_branch_loss(
            model, normal_images, normal_masks, criterion, beta, use_reg,
            adv_train=True, epsilon=eps_train, num_iter=step_train, norm=norm, generator=generator
        )

        # 2. Pseudo-anomalous branch
        images = batch[0].clone()
        foreground_masks = batch[3]
        augmented_images, augmented_masks = anomaly_generator(images, foreground_masks)
        augmented_masks = label_patch(patchify(augmented_masks, model.patch_size))
        augmented_images, augmented_masks = augmented_images.to(device), augmented_masks.to(device)

        loss_anom, stats_anom = trades_branch_loss(
            model, augmented_images, augmented_masks, criterion, beta, use_reg,
            adv_train=True, epsilon=eps_train, num_iter=step_train, norm=norm, generator=generator
        )

        loss = loss_norm + loss_anom
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        bs = images.shape[0]
        total_sample += bs
        total_loss += loss.item() * bs
        for k in totals:
            totals[k] += (stats_norm[k] + stats_anom[k]) * bs

    return total_loss / max(total_sample, 1), {k: v / max(total_sample, 1) for k, v in totals.items()}


def train_step_ramp(model_adv, model_nat, anomaly_generator, train_loader,
                    optimizer_adv, optimizer_nat, criterion, use_reg, device,
                    step_train, eps_inf, eps_l1, lambda_lp, use_tqdm=True):
    model_adv.train()
    model_nat.train()
    total_sample = 0
    total_loss_adv = 0.0
    totals = {"loss_adv": 0.0, "loss_max": 0.0, "loss_kl": 0.0, "pct_l1": 0.0, "loss_nat": 0.0}

    it = tqdm(train_loader, disable=not use_tqdm, desc="RAMP Training")
    for batch in it:
        # 1. Normal branch
        normal_images = batch[0].to(device)
        normal_masks = torch.zeros(normal_images.shape[0], model_adv.num_patches, device=device)

        # 2. Pseudo-anomalous branch
        images = batch[0].clone()
        foreground_masks = batch[3]
        augmented_images, augmented_masks = anomaly_generator(images, foreground_masks)
        augmented_masks = label_patch(patchify(augmented_masks, model_adv.patch_size))
        augmented_images, augmented_masks = augmented_images.to(device), augmented_masks.to(device)

        # ─── model_adv step (Pure RAMP) ───
        optimizer_adv.zero_grad()
        loss_adv_norm, stats_norm = ramp_branch_loss(
            model_adv, normal_images, normal_masks, criterion,
            lambda_lp=lambda_lp, use_reg=use_reg, adv_train=True,
            eps_inf=eps_inf, eps_l1=eps_l1, num_iter=step_train
        )
        loss_adv_norm.backward()

        loss_adv_anom, stats_anom = ramp_branch_loss(
            model_adv, augmented_images, augmented_masks, criterion,
            lambda_lp=lambda_lp, use_reg=use_reg, adv_train=True,
            eps_inf=eps_inf, eps_l1=eps_l1, num_iter=step_train
        )
        loss_adv_anom.backward()
        optimizer_adv.step()

        # ─── model_nat step (Clean Natural BCE) ───
        optimizer_nat.zero_grad()
        feat_nat_norm, attn_nat_norm = model_nat.feature_extractor(normal_images, use_reg)
        score_nat_norm = model_nat.discriminator(feat_nat_norm)
        loss_nat_norm = criterion(score_nat_norm, normal_masks, attn_nat_norm)
        loss_nat_norm.backward()

        feat_nat_anom, attn_nat_anom = model_nat.feature_extractor(augmented_images, use_reg)
        score_nat_anom = model_nat.discriminator(feat_nat_anom)
        loss_nat_anom = criterion(score_nat_anom, augmented_masks, attn_nat_anom)
        loss_nat_anom.backward()
        optimizer_nat.step()

        bs = images.shape[0]
        loss_adv_total = loss_adv_norm.item() + loss_adv_anom.item()
        loss_nat_total = loss_nat_norm.item() + loss_nat_anom.item()
        loss_max_total = stats_norm["loss_max"] + stats_anom["loss_max"]
        loss_kl_total  = stats_norm["loss_kl"]  + stats_anom["loss_kl"]
        pct_l1_avg     = (stats_norm["pct_l1_chosen"] + stats_anom["pct_l1_chosen"]) / 2.0

        total_sample += bs
        total_loss_adv += loss_adv_total * bs
        totals["loss_adv"] += loss_adv_total * bs
        totals["loss_max"] += loss_max_total * bs
        totals["loss_kl"]  += loss_kl_total * bs
        totals["pct_l1"]   += pct_l1_avg * bs
        totals["loss_nat"] += loss_nat_total * bs

    return total_loss_adv / max(total_sample, 1), {k: v / max(total_sample, 1) for k, v in totals.items()}
