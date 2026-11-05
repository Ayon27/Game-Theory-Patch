import seed
import torch
import random
import numpy as np
from tqdm import tqdm
import torch.optim as optim

from patchguard import PatchGuard
from utils import get_dataloader, save_model, log_loss, patchify, label_patch
from loss import Loss
from trades import trades_branch_loss
from pseudo_anomaly import AnomalyGenerator

import matplotlib.pyplot as plt
import os 

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def log_components(epoch, class_name, stats, filepath="./loss_log.txt"):
    with open(filepath, "a") as f:
        parts = " ".join(f"{k}={v:.6f}" for k, v in stats.items())
        f.write(f"Epoch {epoch} [{class_name}] components : {parts}\n")

def train_step(model, anomaly_generator, train_loader, optimizer, criterion, use_reg, device, args, generator):
    total_sample = 0
    total_loss = 0
    totals = {"natural": 0.0, "kl": 0.0, "reg_adv": 0.0}

    batch_iterator = tqdm(train_loader, disable=not args.use_tqdm, desc="Training Batches")
    for batch in batch_iterator:
        loss = 0

        # ─── Normal branch (masks all zero) ───
        normal_images = batch[0].to(device)
        normal_masks = torch.zeros(normal_images.shape[0], model.num_patches).to(device)
        branch_loss, normal_stats = trades_branch_loss(
            model, normal_images, normal_masks, criterion, args.beta, use_reg,
            args.adv_train, args.epsilon_train, args.step_train, generator)
        loss += branch_loss

        # ─── Pseudo-anomalous branch ───
        images = batch[0].clone()
        foreground_masks = batch[3]

        augmented_images, augmented_masks = anomaly_generator(images, foreground_masks)
        augmented_masks = label_patch(patchify(augmented_masks, model.patch_size))
        augmented_images, augmented_masks = augmented_images.to(device), augmented_masks.to(device)

        branch_loss, anomaly_stats = trades_branch_loss(
            model, augmented_images, augmented_masks, criterion, args.beta, use_reg,
            args.adv_train, args.epsilon_train, args.step_train, generator)
        loss += branch_loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_sample += images.shape[0]
        total_loss += loss.item() * images.shape[0]
        for k in totals:
            totals[k] += (normal_stats[k] + anomaly_stats[k]) * images.shape[0]
    
    return total_loss / total_sample, {k: v / total_sample for k, v in totals.items()}


def train(model, anomaly_generator, train_loader, optimizer, lr_scheduler, criterion, use_reg, epochs, device, ckpt_path, args, generator, loss_log_path):
    model.train()
    
    epoch_iterator = tqdm(range(epochs), disable=not args.use_tqdm, desc="Epochs")
    for epoch in epoch_iterator:
        total_loss, stats = train_step(model, anomaly_generator, train_loader, optimizer, criterion, use_reg, device, args, generator)
        lr_scheduler.step()

        # Keys sort after "loss", so custom_experiments/core/config.py still parses "loss=" first.
        epoch_iterator.set_postfix(loss=total_loss, nat=stats["natural"], rob_kl=stats["kl"])
        log_loss(epoch, total_loss, loss_log_path)
        log_components(epoch, args.class_name, stats, loss_log_path)

        if args.adv_train and epoch == 0 and stats["kl"] == 0.0:
            print("[WARNING] TRADES robust KL is exactly 0 after the first epoch: the inner attack is not moving.", flush=True)

        if (epoch % 20 == 0) and (epoch > int(epochs / 2)):
            save_model(model, ckpt_path + f"/patchguard_epoch_{epoch}.pth")


def run_train(args):
    set_seed(args.seed)

    ckpt_path = os.path.join(args.checkpoint_dir, f"checkpoints_{args.dataset}_{args.class_name}_pgd{args.step_train}")
    os.makedirs(ckpt_path, exist_ok=True)

    # Per-class loss log (dataset + class + steps in the name), truncated at the start of the run.
    # Avoids the interleaving of the shared ./loss_log.txt when a job trains several classes.
    loss_log_path = os.path.join(ckpt_path, f"loss_log_{args.dataset}_{args.class_name}.txt")
    open(loss_log_path, "w").close()


    device = torch.device("cuda" if args.device != "cpu" and torch.cuda.is_available() else "cpu")
    model = PatchGuard(args, device).to(device)

    train_loader, _ = get_dataloader(args.image_size, args.dataset_dir, args.dataset, args.class_name, args.train_batch_size, args.test_batch_size, args.num_workers, args.seed)
    
    optimizer = optim.AdamW(model.parameters(), lr=args.lr)
    lr_scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * args.lr_decay_factor)
    
    criterion = Loss(args.reg_type, device, model.num_patches)

    anomaly_generator = AnomalyGenerator(args.dataset, args.class_name, args.seed)  

    # Dedicated RNG for the TRADES random start, so the global RNG streams stay as in Project_Patch.
    generator = torch.Generator(device=device)
    generator.manual_seed(args.seed)

    print(f"TRADES training | adv_train={args.adv_train} beta={args.beta} "
          f"eps={args.epsilon_train * 255:.1f}/255 steps={args.step_train} "
          f"alpha={2.5 * args.epsilon_train / max(args.step_train, 1) * 255:.3f}/255 reg={args.use_reg}", flush=True)

    print(f"Per-epoch loss components logged to {loss_log_path}", flush=True)

    train(model, anomaly_generator, train_loader, optimizer, lr_scheduler, criterion, args.use_reg, args.epochs, device, ckpt_path, args, generator, loss_log_path)

    save_model(model, args.checkpoint_dir+f"patchguard_{args.dataset}_{args.class_name}_pgd{args.step_train}_last_epoch.pth")
