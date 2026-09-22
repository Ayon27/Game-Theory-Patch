"""
Adversarial Training Engine for VisA and MVTec
==============================================
Implements both the DM-Improves-AT (Wang et al., 2023) TRADES + Weight Averaging
methodology and standard PGD-AT for anomaly detection models (WRN, RAMP, DINO).
Supports image-level binary classification and patch-level anomaly detection.
"""

import os
import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR

from configs.default_config import DEFAULT_CONFIG, set_seed, get_class_beta
from datasets.utils import get_dataloader, patchify, label_patch
from datasets.pseudo_anomaly import AnomalyGenerator
from models.model_wrapper import get_model
from attacks.attack_suite import generate_pgd_adversarial
from training.losses import UnifiedLoss, trades_loss
from training.wa_trainer import WeightAveraging, get_parameter_groups
from utils import cleanup_gpu


def _backward(loss, scaler, use_scaler):
    if use_scaler:
        scaler.scale(loss).backward()
    else:
        loss.backward()


def _clip_and_step(optimizer, scaler, use_scaler, model, clip_grad):
    if use_scaler:
        if clip_grad > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
        scaler.step(optimizer)
        scaler.update()
    else:
        if clip_grad > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
        optimizer.step()


def _maybe_resize(images, model_size):
    """Resize images to model_size if specified (e.g. optional target_size downsampling)."""
    if model_size is not None and (images.shape[-1] != model_size or images.shape[-2] != model_size):
        return F.interpolate(images, size=(model_size, model_size), mode="bilinear", align_corners=False)
    return images


def train_epoch_trades(model,
                       anomaly_generator,
                       train_loader,
                       optimizer,
                       device: str = DEFAULT_CONFIG["device"],
                       wa_helper: WeightAveraging = None,
                       global_step: int = 0,
                       epsilon_train: float = DEFAULT_CONFIG["epsilon_train"],
                       step_train: int = DEFAULT_CONFIG["step_train"],
                       beta: float = DEFAULT_CONFIG["beta"],
                       label_smoothing: float = DEFAULT_CONFIG["ls"],
                       pos_weight: float = DEFAULT_CONFIG["pos_weight"],
                       clip_grad: float = DEFAULT_CONFIG["clip_grad"],
                       mode: str = DEFAULT_CONFIG["mode"],
                       patch_size: int = DEFAULT_CONFIG["patch_size"],
                       adv_train: bool = DEFAULT_CONFIG["adv_train"],
                       scaler=None,
                       use_amp: bool = DEFAULT_CONFIG["use_amp"],
                       amp_dtype=torch.bfloat16):
    """
    Runs one training epoch using the DM-Improves-AT TRADES + Weight Averaging recipe.
    Supports optional target_size downsampling, native AMP, and decoupled backpropagation.
    """
    model.train()
    total_loss = 0.0
    total_clean = 0.0
    total_robust = 0.0
    total_samples = 0
    step = global_step
    use_scaler = (scaler is not None and getattr(scaler, "is_enabled", lambda: False)())
    model_size = getattr(model, "target_size", None)
    eff_steps = step_train if adv_train else 0
    eff_beta = beta if adv_train else 0.0

    for batch in train_loader:
        clean_images = batch[0].to(device)
        foreground_masks = batch[3].to(device)
        bs = clean_images.size(0)
        img_dim = clean_images.shape[-1]

        # Pre-resize images if target_size is configured
        clean_in = _maybe_resize(clean_images, model_size)

        # 1. Normal Samples TRADES
        norm_labels = torch.zeros(bs, dtype=torch.long, device=device)
        norm_masks = torch.zeros(bs, (img_dim // patch_size)**2, device=device)

        optimizer.zero_grad()
        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
            loss_norm, m_norm = trades_loss(
                model=model,
                x_natural=clean_in,
                y=norm_labels,
                masks=norm_masks,
                step_size=2.0 / 255.0,
                epsilon=epsilon_train,
                perturb_steps=eff_steps,
                beta=eff_beta,
                label_smoothing=label_smoothing,
                pos_weight=pos_weight,
                mode=mode
            )
            scaled_norm = 0.5 * loss_norm

        norm_loss_val = float(loss_norm.item())
        if not math.isfinite(norm_loss_val):
            optimizer.zero_grad()
            del loss_norm, scaled_norm
            print(f"[WARNING] NaN/Inf in normal TRADES loss, skipping batch", flush=True)
            continue

        _backward(scaled_norm, scaler, use_scaler)
        del loss_norm, scaled_norm

        # 2. Pseudo-Anomalies TRADES
        aug_images, aug_masks = anomaly_generator(clean_images, foreground_masks)
        aug_images = aug_images.to(device)
        aug_masks = aug_masks.to(device)
        patch_masks = label_patch(patchify(aug_masks, patch_size=patch_size)).to(device)
        anom_labels = torch.ones(bs, dtype=torch.long, device=device)

        aug_in = _maybe_resize(aug_images, model_size)

        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
            loss_anom, m_anom = trades_loss(
                model=model,
                x_natural=aug_in,
                y=anom_labels,
                masks=patch_masks,
                step_size=2.0 / 255.0,
                epsilon=epsilon_train,
                perturb_steps=eff_steps,
                beta=eff_beta,
                label_smoothing=label_smoothing,
                pos_weight=pos_weight,
                mode=mode
            )
            scaled_anom = 0.5 * loss_anom

        anom_loss_val = float(loss_anom.item())
        if not math.isfinite(anom_loss_val):
            optimizer.zero_grad()
            del loss_anom, scaled_anom
            print(f"[WARNING] NaN/Inf in anomaly TRADES loss, skipping batch", flush=True)
            continue

        _backward(scaled_anom, scaler, use_scaler)
        del loss_anom, scaled_anom

        _clip_and_step(optimizer, scaler, use_scaler, model, clip_grad)

        batch_loss = 0.5 * (norm_loss_val + anom_loss_val)
        batch_clean = 0.5 * (m_norm.get("clean_loss", norm_loss_val) + m_anom.get("clean_loss", anom_loss_val))
        batch_robust = 0.5 * (m_norm.get("robust_loss", 0.0) + m_anom.get("robust_loss", 0.0))

        # Update Weight Averaging shadow model
        if wa_helper is not None:
            wa_helper.update(model, step=step)
        step += 1

        total_loss += batch_loss * bs
        total_clean += batch_clean * bs
        total_robust += batch_robust * bs
        total_samples += bs

    avg_loss = total_loss / total_samples if total_samples > 0 else 0.0
    avg_clean = total_clean / total_samples if total_samples > 0 else 0.0
    avg_robust = total_robust / total_samples if total_samples > 0 else 0.0
    metrics = {
        "total": avg_loss,
        "clean": avg_clean,
        "robust": avg_robust,
    }
    return metrics, step


def train_epoch_pgd_at(model,
                       anomaly_generator,
                       train_loader,
                       optimizer,
                       criterion,
                       device: str = DEFAULT_CONFIG["device"],
                       epsilon_train: float = DEFAULT_CONFIG["epsilon_train"],
                       step_train: int = DEFAULT_CONFIG["step_train"],
                       adv_train: bool = DEFAULT_CONFIG["adv_train"],
                       clip_grad: float = DEFAULT_CONFIG["clip_grad"],
                       mode: str = DEFAULT_CONFIG["mode"],
                       patch_size: int = DEFAULT_CONFIG["patch_size"],
                       scaler=None,
                       use_amp: bool = DEFAULT_CONFIG["use_amp"],
                       amp_dtype=torch.bfloat16):
    """
    Runs one training epoch using standard PGD min-max adversarial training.
    Supports optional target_size downsampling, native AMP, and decoupled backpropagation.
    """
    model.train()
    total_loss = 0.0
    total_samples = 0
    use_scaler = (scaler is not None and getattr(scaler, "is_enabled", lambda: False)())
    model_size = getattr(model, "target_size", None)

    for batch in train_loader:
        clean_images = batch[0].to(device)
        foreground_masks = batch[3].to(device)
        bs = clean_images.size(0)
        img_dim = clean_images.shape[-1]

        clean_in = _maybe_resize(clean_images, model_size)

        # 1. Normal samples branch
        normal_batches = [clean_in]
        if adv_train:
            adv_normal = generate_pgd_adversarial(
                model=model,
                images=clean_in,
                labels=torch.zeros(bs, dtype=torch.long, device=device),
                masks=torch.zeros(bs, (img_dim // patch_size)**2, device=device),
                epsilon=epsilon_train,
                steps=step_train,
                mode=mode
            )
            normal_batches.append(adv_normal)

        norm_weight = 0.5 / len(normal_batches)
        batch_loss_val = 0.0

        optimizer.zero_grad()
        for imgs in normal_batches:
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                outputs = model(imgs)
                norm_labels = torch.zeros(bs, dtype=torch.long, device=device)
                norm_patch_masks = torch.zeros(bs, (img_dim // patch_size)**2, device=device)
                sub_loss = criterion(outputs, norm_labels, norm_patch_masks) * norm_weight

            _backward(sub_loss, scaler, use_scaler)
            batch_loss_val += sub_loss.item()
            del outputs, sub_loss

        # 2. Pseudo-anomalous samples branch
        aug_images, aug_masks = anomaly_generator(clean_images, foreground_masks)
        aug_images = aug_images.to(device)
        aug_masks = aug_masks.to(device)
        patch_masks = label_patch(patchify(aug_masks, patch_size=patch_size)).to(device)

        aug_in = _maybe_resize(aug_images, model_size)

        anomaly_batches = [aug_in]
        if adv_train:
            adv_anom = generate_pgd_adversarial(
                model=model,
                images=aug_in,
                labels=torch.ones(bs, dtype=torch.long, device=device),
                masks=patch_masks,
                epsilon=epsilon_train,
                steps=step_train,
                mode=mode
            )
            anomaly_batches.append(adv_anom)

        anom_weight = 0.5 / len(anomaly_batches)
        for imgs in anomaly_batches:
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                outputs = model(imgs)
                anom_labels = torch.ones(bs, dtype=torch.long, device=device)
                sub_loss = criterion(outputs, anom_labels, patch_masks) * anom_weight

            _backward(sub_loss, scaler, use_scaler)
            batch_loss_val += sub_loss.item()
            del outputs, sub_loss

        _clip_and_step(optimizer, scaler, use_scaler, model, clip_grad)

        total_loss += batch_loss_val * bs
        total_samples += bs

    return total_loss / total_samples if total_samples > 0 else 0.0


def run_adversarial_training(config: dict):
    """
    Executes adversarial training for custom models on VisA and MVTec.
    Supports both DM-Improves-AT (TRADES + WA) and standard PGD-AT.
    """
    set_seed(config.get("seed", DEFAULT_CONFIG["seed"]))
    device = config.get("device", DEFAULT_CONFIG["device"])
    if torch.cuda.is_available() and "cuda" in str(device):
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    dataset_name = config.get("dataset", DEFAULT_CONFIG["dataset"]).lower()
    class_name = config.get("class_name", DEFAULT_CONFIG["class_name"]).lower()
    model_name = config.get("model_name", DEFAULT_CONFIG["model_name"]).lower()
    training_type = config.get("training_type", DEFAULT_CONFIG["training_type"]).lower()
    mode = config.get("mode", DEFAULT_CONFIG["mode"])
    image_size = config.get("image_size", DEFAULT_CONFIG["image_size"])
    epochs = config.get("epochs", DEFAULT_CONFIG["epochs"])
    train_batch_size = config.get("train_batch_size", DEFAULT_CONFIG["train_batch_size"])
    test_batch_size = config.get("test_batch_size", DEFAULT_CONFIG["test_batch_size"])
    lr = config.get("lr", DEFAULT_CONFIG["lr"])
    weight_decay = config.get("weight_decay", DEFAULT_CONFIG["weight_decay"])
    training_mode = config.get("training_mode", DEFAULT_CONFIG["training_mode"]).lower()
    raw_beta = config.get("beta", DEFAULT_CONFIG["beta"])
    beta = get_class_beta(dataset_name, class_name, raw_beta)
    tau = config.get("tau", DEFAULT_CONFIG["tau"])
    label_smoothing = config.get("ls", DEFAULT_CONFIG["ls"])
    pos_weight = config.get("pos_weight", DEFAULT_CONFIG["pos_weight"])
    optimizer_type = config.get("optimizer", DEFAULT_CONFIG["optimizer"]).lower()
    clip_grad = config.get("clip_grad", DEFAULT_CONFIG["clip_grad"])
    step_train = config.get("step_train", DEFAULT_CONFIG["step_train"])
    epsilon_train = config.get("epsilon_train", DEFAULT_CONFIG["epsilon_train"])
    checkpoint_dir = config.get("checkpoint_dir", DEFAULT_CONFIG["checkpoint_dir"])
    patch_size = config.get("patch_size", DEFAULT_CONFIG["patch_size"])

    save_dir = os.path.join(checkpoint_dir, model_name)
    os.makedirs(save_dir, exist_ok=True)
    save_path_last = os.path.join(save_dir, f"{dataset_name}_{class_name}_last.pth")
    save_path_wa = os.path.join(save_dir, f"{dataset_name}_{class_name}_wa.pth")

    adaptive_note = " (Adaptive subtle defect tuning)" if beta != raw_beta else ""
    print("=" * 75)
    print(f"STARTING ADVERSARIAL TRAINING: {model_name.upper()} ON {dataset_name.upper()} ({class_name})")
    print(f"Training Mode: {training_mode.upper()} | Optimizer: {optimizer_type.upper()} | Device: {device}")
    print(f"Mode: {mode} | Train Batch: {train_batch_size} | Epochs: {epochs} | LR: {lr}")
    if training_mode == "trades":
        print(f"TRADES Beta: {beta}{adaptive_note} | Pos Weight: {pos_weight} | WA Decay (tau): {tau} | Label Smoothing: {label_smoothing}")
    print(f"PGD Steps: {step_train} | Epsilon: {epsilon_train * 255:.1f}/255 | Clip Grad: {clip_grad}")
    print(f"Outputs: {save_path_last} | {save_path_wa}")
    print("=" * 75)

    # 1. Prepare DataLoaders
    train_loader, test_loader = get_dataloader(
        dataset_name=dataset_name,
        class_name=class_name,
        data_dir=config.get("data_dir", DEFAULT_CONFIG["data_dir"]),
        image_size=image_size,
        train_batch_size=train_batch_size,
        test_batch_size=test_batch_size,
        num_workers=config.get("num_workers", DEFAULT_CONFIG["num_workers"]),
        seed=config.get("seed", DEFAULT_CONFIG["seed"]),
    )

    # 2. Build Model
    expert_wrapper = get_model(
        model_name=model_name,
        training_type=training_type,
        mode=mode,
        num_classes=config.get("num_classes", DEFAULT_CONFIG["num_classes"]),
        image_size=image_size,
        device=device,
        gradient_checkpointing=config.get("gradient_checkpointing", DEFAULT_CONFIG["gradient_checkpointing"]),
        target_size=config.get("target_size", DEFAULT_CONFIG["target_size"]),
        pretrained=config.get("pretrained", DEFAULT_CONFIG["pretrained"]),
        pretrained_path=config.get("pretrained_path", DEFAULT_CONFIG["pretrained_path"]),
        triage_mode=config.get("triage_mode", DEFAULT_CONFIG["triage_mode"])
    )

    # 3. Setup Optimizer with parameter grouping (0 decay on BN)
    param_groups = get_parameter_groups(expert_wrapper, weight_decay=weight_decay)
    if optimizer_type == "sgd":
        optimizer = optim.SGD(param_groups, lr=lr, momentum=0.9, nesterov=True)
    else:
        optimizer = optim.AdamW(param_groups, lr=lr)

    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    anomaly_generator = AnomalyGenerator(dataset_name=dataset_name, class_name=class_name)

    # 4. Setup AMP & Scaler (Native Mixed Precision)
    use_amp = config.get("use_amp", DEFAULT_CONFIG["use_amp"]) and ("cuda" in str(device))
    amp_dtype_str = config.get("amp_dtype", DEFAULT_CONFIG["amp_dtype"])
    if amp_dtype_str == "bfloat16" and torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        amp_dtype = torch.bfloat16
    else:
        amp_dtype = torch.float16
    scaler = torch.amp.GradScaler('cuda', enabled=(use_amp and amp_dtype == torch.float16))

    if use_amp:
        print(f"Native Mixed Precision Active: AMP ({'BF16' if amp_dtype == torch.bfloat16 else 'FP16'})")

    # 5. Setup Weight Averaging (WA) for DM-Improves-AT
    wa_helper = WeightAveraging(expert_wrapper, tau=tau) if training_mode == "trades" else None
    criterion = UnifiedLoss(mode=mode, label_smoothing=label_smoothing, pos_weight=pos_weight)

    # 6. Training Loop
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
                pos_weight=pos_weight,
                clip_grad=clip_grad,
                mode=mode,
                patch_size=patch_size,
                adv_train=config.get("adv_train", DEFAULT_CONFIG["adv_train"]),
                scaler=scaler,
                use_amp=use_amp,
                amp_dtype=amp_dtype
            )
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
                adv_train=config.get("adv_train", DEFAULT_CONFIG["adv_train"]),
                clip_grad=clip_grad,
                mode=mode,
                patch_size=patch_size,
                scaler=scaler,
                use_amp=use_amp,
                amp_dtype=amp_dtype
            )

        scheduler.step()
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            loss_dict = epoch_loss if isinstance(epoch_loss, dict) else {"total": epoch_loss}
            clean_info = f" (Clean: {loss_dict['clean']:.4f}, Robust: {loss_dict['robust']:.4f})" if "clean" in loss_dict else ""
            print(f"Epoch [{epoch:03d}/{epochs:03d}] - Loss: {loss_dict['total']:.5f}{clean_info} - LR: {scheduler.get_last_lr()[0]:.6f}", flush=True)

        # Checkpoint saving
        if epoch % config.get("save_checkpoint_interval", DEFAULT_CONFIG["save_checkpoint_interval"]) == 0 or epoch == epochs:
            torch.save(expert_wrapper.model.state_dict(), save_path_last)
            print(f"Saved standard model checkpoint to {save_path_last}", flush=True)
            if wa_helper is not None:
                wa_helper.update_bn(train_loader, device=device)
                torch.save(wa_helper.get_model().model.state_dict(), save_path_wa)
                print(f"Saved WA (Weight Averaged) model checkpoint to {save_path_wa}", flush=True)

    elapsed = time.time() - start_time
    print(f"\nTraining completed in {elapsed / 60:.2f} minutes.")
    # Prioritize standard last checkpoint for sharp spatial anomaly localization
    res_path = save_path_last

    # Automated Clean Evaluation Post-Training
    if config.get("eval_clean", DEFAULT_CONFIG["eval_clean"]):
        print("\n" + "-" * 75)
        print(f"RUNNING AUTOMATED CLEAN EVALUATION ON TEST SET ({class_name.upper()})")
        print("-" * 75)
        try:
            last_metrics = expert_wrapper.evaluate_dataloader(test_loader)
            last_topk = last_metrics.get('topk_accuracy', last_metrics.get('accuracy', 0.0))
            last_head = last_metrics.get('head_accuracy', last_metrics.get('calibrated_logit_acc', 0.0))
            print(f"[{class_name.upper()} - LAST] Top-k Acc: {last_topk:.2f}% (Head Acc: {last_head:.2f}%) | "
                  f"Img AUROC: {last_metrics.get('image_auroc', 0.0):.2f}% | "
                  f"Pix AUROC: {last_metrics.get('pixel_auroc', 0.0):.2f}%")

            if wa_helper is not None:
                wa_expert = wa_helper.get_model()
                wa_metrics = wa_expert.evaluate_dataloader(test_loader)
                wa_topk = wa_metrics.get('topk_accuracy', wa_metrics.get('accuracy', 0.0))
                wa_head = wa_metrics.get('head_accuracy', wa_metrics.get('calibrated_logit_acc', 0.0))
                delta_topk = wa_topk - last_topk
                sign = "+" if delta_topk > 0 else ""
                print(f"[{class_name.upper()} - WA  ] Top-k Acc: {wa_topk:.2f}% (Head Acc: {wa_head:.2f}%) | "
                      f"Img AUROC: {wa_metrics.get('image_auroc', 0.0):.2f}% | "
                      f"Pix AUROC: {wa_metrics.get('pixel_auroc', 0.0):.2f}% | WA Gain: {sign}{delta_topk:.2f}%")
        except Exception as e:
            print(f"[WARNING] Post-training clean evaluation encountered an error: {e}")
        print("-" * 75 + "\n")

    del expert_wrapper
    del train_loader, test_loader
    if wa_helper is not None:
        del wa_helper
    cleanup_gpu()

    return res_path
