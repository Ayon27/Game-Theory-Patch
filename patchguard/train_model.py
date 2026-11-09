import seed
import torch
import random
import numpy as np
from tqdm import tqdm
import torch.optim as optim

from patchguard import PatchGuard
from utils import get_dataloader, save_model, log_loss, patchify, label_patch
from loss import Loss
from attack import pgd_attack
from pseudo_anomaly import AnomalyGenerator

import os

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def train_step(model, anomaly_generator, train_loader, optimizer, criterion, use_reg, device, args):
    total_loss = 0
    total_sample = 0

    batch_iterator = tqdm(train_loader, disable=not args.use_tqdm, desc="Training Batches")
    for batch in batch_iterator:
        loss = 0

        # Normal branch
        normal_images = batch[0].to(device)
        normal_masks = torch.zeros(normal_images.shape[0], model.num_patches).to(device)
        if args.adv_train:
            adv_normal_images = pgd_attack(model, normal_images, normal_masks, args.epsilon_train, args.step_train)
            features, attn_weights = model.feature_extractor(adv_normal_images, use_reg)
        else:
            features, attn_weights = model.feature_extractor(normal_images, use_reg)
        scores = model.discriminator(features)
        loss += criterion(scores, normal_masks, attn_weights)

        # Augmented branch
        images = batch[0].clone()
        foreground_masks = batch[3]
        augmented_images, augmented_masks = anomaly_generator(images, foreground_masks)
        augmented_masks = label_patch(patchify(augmented_masks, model.patch_size))
        augmented_images, augmented_masks = augmented_images.to(device), augmented_masks.to(device)
        if args.adv_train:
            adv_augmented_images = pgd_attack(model, augmented_images, augmented_masks, args.epsilon_train, args.step_train)
            features, attn_weights = model.feature_extractor(adv_augmented_images, use_reg)
        else:
            features, attn_weights = model.feature_extractor(augmented_images, use_reg)
        scores = model.discriminator(features)
        loss += criterion(scores, augmented_masks, attn_weights)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_sample += images.shape[0]
        total_loss += loss.item() * images.shape[0]

    return total_loss / total_sample


def train(model, anomaly_generator, train_loader, optimizer, lr_scheduler, criterion, use_reg, epochs, device, ckpt_path, args, loss_log_path):
    model.train()

    epoch_iterator = tqdm(range(epochs), disable=not args.use_tqdm, desc="Epochs")
    for epoch in epoch_iterator:
        total_loss = train_step(model, anomaly_generator, train_loader, optimizer, criterion, use_reg, device, args)
        lr_scheduler.step()

        epoch_iterator.set_postfix(loss=total_loss)
        log_loss(epoch, total_loss, loss_log_path)

        if (epoch % 20 == 0) and (epoch > int(epochs / 2)):
            save_model(model, os.path.join(ckpt_path, f"patchguard_epoch_{epoch}.pth"))


def run_train(args):
    set_seed(args.seed)

    tag = f"pgd{args.step_train}" if args.adv_train else "clean"
    ckpt_path = os.path.join(args.checkpoint_dir, f"checkpoints_{args.dataset}_{args.class_name}_{tag}")
    os.makedirs(ckpt_path, exist_ok=True)

    loss_log_path = os.path.join(ckpt_path, f"loss_log_{args.dataset}_{args.class_name}.txt")
    open(loss_log_path, "w").close()

    device = torch.device("cuda" if args.device != "cpu" and torch.cuda.is_available() else "cpu")
    model = PatchGuard(args, device).to(device)

    train_loader, _ = get_dataloader(args.image_size, args.dataset_dir, args.dataset, args.class_name, args.train_batch_size, args.test_batch_size, args.num_workers, args.seed)

    optimizer = optim.AdamW(model.parameters(), lr=args.lr)
    lr_scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * args.lr_decay_factor)

    criterion = Loss(args.reg_type, device, model.num_patches)
    anomaly_generator = AnomalyGenerator(args.dataset, args.class_name, args.seed)

    print(f"PatchGuard baseline training | adv_train={args.adv_train} steps={args.step_train} eps={args.epsilon_train * 255:.1f}/255", flush=True)

    train(model, anomaly_generator, train_loader, optimizer, lr_scheduler, criterion, args.use_reg, args.epochs, device, ckpt_path, args, loss_log_path)

    save_model(model, os.path.join(args.checkpoint_dir, f"patchguard_{args.dataset}_{args.class_name}.pth"))
