"""
Adversarial Training Engine for VisA and MVTec
==============================================
Implements both the DM-Improves-AT (Wang et al., 2023) TRADES + Weight Averaging
methodology and standard PGD-AT for anomaly detection models (Diffusion, RAMP, DINO).
Supports image-level binary classification and patch-level anomaly detection.
"""

import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR

from configs.default_config import DEFAULT_CONFIG
from datasets.utils import get_dataloader, patchify, label_patch
from datasets.pseudo_anomaly import AnomalyGenerator
from models.model_wrapper import get_model
from attacks.attack_suite import generate_pgd_adversarial
from training.losses import UnifiedLoss, trades_loss
from training.wa_trainer import WeightAveraging, get_parameter_groups


def train_epoch_trades(model,
                       anomaly_generator,
                       train_loader,
                       optimizer,
                       device,
                       wa_helper: WeightAveraging = None,
                       global_step: int = 0,
                       epsilon_train: float = 8.0 / 255.0,
                       step_train: int = 10,
                       beta: float = 5.0,
                       label_smoothing: float = 0.1,
                       clip_grad: float = 1.0,
                       mode: str = "both",
                       patch_size: int = 14):
    """
    Runs one training epoch using the DM-Improves-AT TRADES + Weight Averaging recipe.
    """
    model.train()
    total_loss = 0.0
    total_samples = 0
    step = global_step

    for batch in train_loader:
        clean_images = batch[0].to(device)
        foreground_masks = batch[3].to(device)
        is_aux = batch[4].to(device) if len(batch) >= 5 else torch.zeros(clean_images.size(0), dtype=torch.long, device=device)
        bs = clean_images.size(0)

        # 1. Normal Samples TRADES
        norm_labels = torch.zeros(bs, dtype=torch.long, device=device)
        norm_masks = torch.zeros(bs, (224 // patch_size)**2, device=device)
        loss_norm, m_norm = trades_loss(
            model=model,
            x_natural=clean_images,
            y=norm_labels,
            masks=norm_masks,
            step_size=2.0 / 255.0,
            epsilon=epsilon_train,
            perturb_steps=step_train,
            beta=beta,
            label_smoothing=label_smoothing,
            mode=mode
        )

        # 2. Pseudo-Anomalies TRADES
        aug_images, aug_masks = anomaly_generator(clean_images, foreground_masks)
        aug_images = aug_images.to(device)
        aug_masks = aug_masks.to(device)
        patch_masks = label_patch(patchify(aug_masks, patch_size=patch_size)).to(device)
        anom_labels = torch.ones(bs, dtype=torch.long, device=device)

        loss_anom, m_anom = trades_loss(
            model=model,
            x_natural=aug_images,
            y=anom_labels,
            masks=patch_masks,
            step_size=2.0 / 255.0,
            epsilon=epsilon_train,
            perturb_steps=step_train,
            beta=beta,
            label_smoothing=label_smoothing,
            mode=mode
        )

        batch_loss = 0.5 * (loss_norm + loss_anom)

        optimizer.zero_grad()
        batch_loss.backward()
        if clip_grad > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
        optimizer.step()

        # Update Weight Averaging shadow model
        if wa_helper is not None:
            wa_helper.update(model, step=step)
        step += 1

        total_loss += batch_loss.item() * bs
        total_samples += bs

    avg_loss = total_loss / total_samples if total_samples > 0 else 0.0
    return avg_loss, step


def train_epoch_pgd_at(model,
                       anomaly_generator,
                       train_loader,
                       optimizer,
                       criterion,
                       device,
                       epsilon_train: float = 8.0 / 255.0,
                       step_train: int = 10,
                       adv_train: bool = True,
                       clip_grad: float = 1.0,
                       mode: str = "both",
                       patch_size: int = 14):
    """
    Runs one training epoch using standard PGD min-max adversarial training.
    """
    model.train()
    total_loss = 0.0
    total_samples = 0

    for batch in train_loader:
        clean_images = batch[0].to(device)
        foreground_masks = batch[3].to(device)
        bs = clean_images.size(0)

        # 1. Normal samples branch
        normal_batches = [clean_images]
        if adv_train:
            adv_normal = generate_pgd_adversarial(
                model=model,
                images=clean_images,
                labels=torch.zeros(bs, dtype=torch.long, device=device),
                masks=torch.zeros(bs, (224 // patch_size)**2, device=device),
                epsilon=epsilon_train,
                steps=step_train,
                mode=mode
            )
            normal_batches.append(adv_normal)

        batch_loss = 0.0
        for imgs in normal_batches:
            outputs = model(imgs)
            norm_labels = torch.zeros(bs, dtype=torch.long, device=device)
            norm_patch_masks = torch.zeros(bs, (224 // patch_size)**2, device=device)
            batch_loss = batch_loss + criterion(outputs, norm_labels, norm_patch_masks)

        # 2. Pseudo-anomalous samples branch
        aug_images, aug_masks = anomaly_generator(clean_images, foreground_masks)
        aug_images = aug_images.to(device)
        aug_masks = aug_masks.to(device)
        patch_masks = label_patch(patchify(aug_masks, patch_size=patch_size)).to(device)

        anomaly_batches = [aug_images]
        if adv_train:
            adv_anom = generate_pgd_adversarial(
                model=model,
                images=aug_images,
                labels=torch.ones(bs, dtype=torch.long, device=device),
                masks=patch_masks,
                epsilon=epsilon_train,
                steps=step_train,
                mode=mode
            )
            anomaly_batches.append(adv_anom)

        for imgs in anomaly_batches:
            outputs = model(imgs)
            anom_labels = torch.ones(bs, dtype=torch.long, device=device)
            batch_loss = batch_loss + criterion(outputs, anom_labels, patch_masks)

        optimizer.zero_grad()
        batch_loss.backward()
        if clip_grad > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
        optimizer.step()

        total_loss += batch_loss.item() * bs
        total_samples += bs

    return total_loss / total_samples if total_samples > 0 else 0.0


def run_adversarial_training(config: dict):
    """
    Executes adversarial training for custom models on VisA and MVTec.
    Supports both DM-Improves-AT (TRADES + WA) and standard PGD-AT.
    """
    device = config.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    dataset_name = config.get("dataset", "visa").lower()
    class_name = config.get("class_name", "candle").lower()
    model_name = config.get("model_name", "diffusion").lower()
    mode = config.get("mode", "both")
    image_size = config.get("image_size", 224)
    epochs = config.get("epochs", 100)
    batch_size = config.get("batch_size", config.get("train_batch_size", 16))
    lr = config.get("lr", 0.001)
    weight_decay = config.get("weight_decay", 5e-4)
    training_mode = config.get("training_mode", "trades").lower()
    beta = config.get("beta", 5.0)
    tau = config.get("tau", 0.995)
    label_smoothing = config.get("ls", 0.1)
    optimizer_type = config.get("optimizer", "sgd").lower()
    clip_grad = config.get("clip_grad", 1.0)
    step_train = config.get("step_train", 10)
    epsilon_train = config.get("epsilon_train", 8.0 / 255.0)
    checkpoint_dir = config.get("checkpoint_dir", "./checkpoints")
    patch_size = config.get("patch_size", 14)

    os.makedirs(checkpoint_dir, exist_ok=True)
    save_path_last = os.path.join(checkpoint_dir, f"{model_name}_{dataset_name}_{class_name}_last.pth")
    save_path_wa = os.path.join(checkpoint_dir, f"{model_name}_{dataset_name}_{class_name}_wa.pth")

    print("=" * 75)
    print(f"STARTING ADVERSARIAL TRAINING: {model_name.upper()} ON {dataset_name.upper()} ({class_name})")
    print(f"Training Mode: {training_mode.upper()} | Optimizer: {optimizer_type.upper()} | Device: {device}")
    print(f"Mode: {mode} | Batch Size: {batch_size} | Epochs: {epochs} | LR: {lr}")
    if training_mode == "trades":
        print(f"TRADES Beta: {beta} | WA Decay (tau): {tau} | Label Smoothing: {label_smoothing}")
    print(f"PGD Steps: {step_train} | Epsilon: {epsilon_train * 255:.1f}/255 | Clip Grad: {clip_grad}")
    print(f"Outputs: {save_path_last} | {save_path_wa}")
    print("=" * 75)

    aux_data_filename = config.get("aux_data_filename", None)
    aux_data_dir = config.get("aux_data_dir", "data/diffusion_data")
    auto_generate_diff = config.get("auto_generate_diffusion", True)
    force_diff_gen = config.get("force_diffusion_gen", False)

    if aux_data_filename is None:
        potential_aux = os.path.join(aux_data_dir, f"{dataset_name}_{class_name}_aux.npz")
        if os.path.exists(potential_aux) and not force_diff_gen:
            aux_data_filename = potential_aux
            print(f"Auto-detected auxiliary diffusion pool: {aux_data_filename}")
        elif auto_generate_diff and (model_name == "diffusion" or config.get("unsup_fraction", 0) > 0):
            print(f"\n[Auto-Diffusion Integration] Auxiliary pool not found. Triggering Diffusion generation for {dataset_name}/{class_name}...")
            from training.diffusion_engine import ensure_diffusion_aux_pool
            aux_data_filename = ensure_diffusion_aux_pool(
                dataset_name=dataset_name,
                class_name=class_name,
                data_dir=config.get("data_dir", "data"),
                aux_data_dir=aux_data_dir,
                checkpoint_dir=checkpoint_dir,
                epochs=config.get("diffusion_epochs", 50),
                batch_size=batch_size,
                lr=config.get("diffusion_lr", 1e-4),
                image_size=image_size,
                generate_samples=config.get("aux_pool_size", 2000),
                ddim_steps=config.get("ddim_steps", 25),
                force_generate=force_diff_gen,
                device=device
            )
            import gc
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    unsup_fraction = config.get("unsup_fraction", 0.7)
    if aux_data_filename is not None and os.path.exists(aux_data_filename):
        print(f"Auxiliary Diffusion Stream Active: {aux_data_filename} (unsup_fraction: {unsup_fraction:.2f})")

    # 1. Prepare DataLoaders
    train_loader, test_loader = get_dataloader(
        dataset_name=dataset_name,
        class_name=class_name,
        data_dir=config.get("data_dir", "data"),
        image_size=image_size,
        train_batch_size=batch_size,
        test_batch_size=batch_size,
        num_workers=config.get("num_workers", 2),
        seed=config.get("seed", 42),
        aux_data_filename=aux_data_filename,
        unsup_fraction=unsup_fraction
    )

    # 2. Build Model
    expert_wrapper = get_model(
        model_name=model_name,
        mode=mode,
        num_classes=config.get("num_classes", 2),
        image_size=image_size,
        device=device
    )

    # 3. Setup Optimizer with parameter grouping (0 decay on BN)
    param_groups = get_parameter_groups(expert_wrapper, weight_decay=weight_decay)
    if optimizer_type == "sgd":
        optimizer = optim.SGD(param_groups, lr=lr, momentum=0.9, nesterov=True)
    else:
        optimizer = optim.AdamW(param_groups, lr=lr)

    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    anomaly_generator = AnomalyGenerator(dataset_name=dataset_name, class_name=class_name)

    # 4. Setup Weight Averaging (WA) for DM-Improves-AT
    wa_helper = WeightAveraging(expert_wrapper, tau=tau) if training_mode == "trades" else None
    criterion = UnifiedLoss(mode=mode, label_smoothing=label_smoothing)

    # 5. Training Loop
    start_time = time.time()
    global_step = 0

    for epoch in range(1, epochs + 1):
        if training_mode == "trades":
            epoch_loss, global_step = train_epoch_trades(
                model=expert_wrapper,
                anomaly_generator=anomaly_generator,
                train_loader=train_loader,
                optimizer=optimizer,
                device=device,
                wa_helper=wa_helper,
                global_step=global_step,
                epsilon_train=epsilon_train,
                step_train=step_train,
                beta=beta,
                label_smoothing=label_smoothing,
                clip_grad=clip_grad,
                mode=mode,
                patch_size=patch_size
            )
            # Calibrate BatchNorm on WA shadow model at epoch end
            if wa_helper is not None:
                wa_helper.update_bn(train_loader, device=device)
        else:
            epoch_loss = train_epoch_pgd_at(
                model=expert_wrapper,
                anomaly_generator=anomaly_generator,
                train_loader=train_loader,
                optimizer=optimizer,
                criterion=criterion,
                device=device,
                epsilon_train=epsilon_train,
                step_train=step_train,
                adv_train=config.get("adv_train", True),
                clip_grad=clip_grad,
                mode=mode,
                patch_size=patch_size
            )

        scheduler.step()
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(f"Epoch [{epoch:03d}/{epochs:03d}] - Loss: {epoch_loss:.5f} - LR: {scheduler.get_last_lr()[0]:.6f}")

        # Checkpoint saving
        if epoch % config.get("save_checkpoint_interval", 20) == 0 or epoch == epochs:
            torch.save(expert_wrapper.model.state_dict(), save_path_last)
            print(f"Saved standard model checkpoint to {save_path_last}")
            if wa_helper is not None:
                torch.save(wa_helper.get_model().model.state_dict(), save_path_wa)
                print(f"Saved WA (Weight Averaged) model checkpoint to {save_path_wa}")

    elapsed = time.time() - start_time
    print(f"\nTraining completed in {elapsed / 60:.2f} minutes.")
    res_path = save_path_wa if wa_helper is not None else save_path_last

    del expert_wrapper
    del train_loader, test_loader
    if wa_helper is not None:
        del wa_helper
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return res_path
