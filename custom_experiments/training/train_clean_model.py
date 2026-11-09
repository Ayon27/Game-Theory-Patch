import os
import sys
import argparse
import torch
import torch.optim as optim
from tqdm import tqdm

# Add core to path
_core_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'core')
if _core_dir not in sys.path:
    sys.path.append(_core_dir)

_workspace = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_patchguard_dir = os.path.join(_workspace, 'patchguard')
if _patchguard_dir not in sys.path:
    sys.path.append(_patchguard_dir)

import seed
from config import (CLASSES, CLASS_PARTITIONS, DATASET, DATASET_DIR, LOGS_DIR,
                    BATCH_SIZE, EPOCHS, get_ckpt_dir, log)

from patchguard import PatchGuard
from utils import get_dataloader, save_model, log_loss
from loss import Loss
from pseudo_anomaly import AnomalyGenerator
from trainer import PatchGuardModelArgs, set_seed, train_step_clean


def parse_args():
    parser = argparse.ArgumentParser(description="Clean Model Training (Decoupled on top of PatchGuard)")
    parser.add_argument("--method", type=str, default="trades", choices=["trades", "ramp", "both"],
                        help="Baseline designation: 'trades', 'ramp', or 'both' (default: 'trades').")
    parser.add_argument("--part", type=int, choices=sorted(CLASS_PARTITIONS),
                        help=f"Partition index (1-{len(CLASS_PARTITIONS)}), each handles 2 classes.")
    parser.add_argument("--classes", type=str, nargs="+", help="Specific class names to train.")
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="Number of training epochs.")
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE, help="Training batch size.")
    parser.add_argument("--lr", type=float, default=0.0008, help="Initial learning rate.")
    parser.add_argument("--lr_decay_factor", type=float, default=0.0125, help="Cosine annealing minimum LR factor.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument("--no_tqdm", action="store_false", dest="use_tqdm", default=True)
    parser.add_argument("--log_file", type=str, default=None, help="Custom log file path.")
    return parser.parse_args()


def train_single_class_clean(cls, args, target_dirs, log_file, device):
    primary_dir = target_dirs[0]
    ckpt_subdir = os.path.join(primary_dir, f"checkpoints_{DATASET}_{cls}_clean")
    os.makedirs(ckpt_subdir, exist_ok=True)
    loss_log_path = os.path.join(ckpt_subdir, f"loss_log_{DATASET}_{cls}.txt")
    open(loss_log_path, "w").close()

    model_args = PatchGuardModelArgs()
    model = PatchGuard(model_args, device).to(device)

    train_loader, _ = get_dataloader(
        model_args.image_size, DATASET_DIR, DATASET, cls,
        args.batch_size, args.batch_size, 2, args.seed
    )

    optimizer = optim.AdamW(model.parameters(), lr=args.lr)
    lr_scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * args.lr_decay_factor)
    criterion = Loss("KL_divergence", device, model.num_patches)
    anomaly_generator = AnomalyGenerator(DATASET, cls, args.seed)

    log(f"Clean training started for {cls}", log_file)

    it = tqdm(range(args.epochs), disable=not args.use_tqdm, desc=f"Clean [{cls}]")
    for epoch in it:
        total_loss = train_step_clean(
            model, anomaly_generator, train_loader, optimizer, criterion,
            use_reg=True, device=device, use_tqdm=args.use_tqdm
        )
        lr_scheduler.step()
        it.set_postfix(loss=total_loss)
        log_loss(epoch, total_loss, loss_log_path)

        if epoch == 0 or (epoch + 1) % 50 == 0 or (epoch + 1) == args.epochs:
            log(f"Epoch {epoch+1}/{args.epochs} - Loss: {total_loss:.4f}", log_file)

        if (epoch % 20 == 0) and (epoch > int(args.epochs / 2)):
            save_model(model, os.path.join(ckpt_subdir, f"patchguard_epoch_{epoch}.pth"))

    # Save to all target dirs
    for t_dir in target_dirs:
        final_path = os.path.join(t_dir, f"patchguard_{DATASET}_{cls}.pth")
        save_model(model, final_path)
        log(f"Model saved to: {final_path}", log_file)


def main():
    args = parse_args()
    set_seed(args.seed)

    if args.classes:
        unknown = [c for c in args.classes if c not in CLASSES]
        if unknown:
            raise SystemExit(f"Unknown {DATASET} classes: {unknown}. Valid: {CLASSES}")
        target_classes = args.classes
        part_str = "_".join(target_classes)
    elif args.part is not None:
        target_classes = CLASS_PARTITIONS[args.part]
        part_str = f"part{args.part}"
    else:
        target_classes = CLASSES
        part_str = "all"

    if args.method == "both":
        target_dirs = [get_ckpt_dir("clean", "trades"), get_ckpt_dir("clean", "ramp")]
    else:
        target_dirs = [get_ckpt_dir("clean", args.method)]

    if args.log_file:
        log_file = args.log_file
    else:
        log_file = os.path.join(LOGS_DIR, f"train_clean_{args.method}_{part_str}.log")

    os.makedirs(os.path.dirname(os.path.abspath(log_file)), exist_ok=True)
    with open(log_file, "w") as f:
        f.write("")

    log("=" * 60, log_file)
    log(f"STARTING CLEAN MODEL TRAINING ({DATASET.upper()} {args.method.upper()} {part_str.upper()})", log_file)
    log(f"Classes to train: {target_classes}", log_file)
    log(f"Target Checkpoint Dirs: {target_dirs}", log_file)
    log("=" * 60, log_file)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    failed_classes = []

    for cls in target_classes:
        log(f"\nTraining Class: {cls} (Clean)", log_file)
        try:
            train_single_class_clean(cls, args, target_dirs, log_file, device)
        except Exception as e:
            log(f"Training FAILED for class: {cls}. Error: {e}", log_file)
            import traceback
            log(traceback.format_exc(), log_file)
            failed_classes.append(cls)

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    log("\n" + "=" * 60, log_file)
    log("CLEAN TRAINING COMPLETED", log_file)
    log("=" * 60, log_file)

    if failed_classes:
        sys.exit(1)


if __name__ == "__main__":
    main()
