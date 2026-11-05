import os
import sys
import argparse
import torch

# Add core to path
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'core'))
import seed
from config import (CLASSES, CLASS_PARTITIONS, DATASET, ADV_MODEL_CKPT_DIR, DATASET_DIR, LOGS_DIR,
                    CUSTOM_EXP_DIR, BATCH_SIZE, EPOCHS, TRADES_BETA, log, run_command)

def parse_args():
    parser = argparse.ArgumentParser(description="Train Adversarial (TRADES) PatchGuard Models in Partitions")
    parser.add_argument("--part", type=int, choices=sorted(CLASS_PARTITIONS), help=f"Partition index (1-{len(CLASS_PARTITIONS)}), each handles 2 classes.")
    parser.add_argument("--classes", type=str, nargs="+", help="Specific class names to train.")
    parser.add_argument("--step_train", type=int, default=50, help="Attack steps for adversarial training (default: 50).")
    parser.add_argument("--epsilon_train", type=float, default=8, help="Epsilon value for adversarial training (default: 8).")
    parser.add_argument("--beta", type=float, default=TRADES_BETA, help=f"TRADES robust-term weight (default: {TRADES_BETA}).")
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="Number of training epochs.")
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE, help="Training batch size.")
    parser.add_argument("--log_file", type=str, default=None, help="Custom log file path.")
    return parser.parse_args()

def main():
    args = parse_args()

    # Determine classes to train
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

    # Determine log file
    if args.log_file:
        log_file = args.log_file
    else:
        log_file = os.path.join(LOGS_DIR, f"train_adv_model_{part_str}.log")

    os.makedirs(os.path.dirname(os.path.abspath(log_file)), exist_ok=True)
    os.makedirs(ADV_MODEL_CKPT_DIR, exist_ok=True)

    # Clear log file each time
    with open(log_file, "w") as f:
        f.write("")

    log("=" * 60, log_file)
    log(f"STARTING ADVERSARIAL (TRADES) MODEL TRAINING ({DATASET.upper()} {part_str.upper()})", log_file)
    log(f"Classes to train: {target_classes}", log_file)
    log(f"Batch Size: {args.batch_size}, Epochs: {args.epochs}, Step: {args.step_train}, Eps: {args.epsilon_train}/255, Beta: {args.beta}", log_file)
    log("=" * 60, log_file)

    for cls in target_classes:
        log(f"\nTraining Class: {cls}", log_file)

        train_cmd = (
            f"python main.py --mode train --class_name {cls} --dataset {DATASET} "
            f"--dataset_dir {DATASET_DIR} --checkpoint_dir {ADV_MODEL_CKPT_DIR}/ "
            f"--epochs {args.epochs} --train_batch_size {args.batch_size} "
            f"--step_train {args.step_train} --epsilon_train {args.epsilon_train} --beta {args.beta}"
        )

        success, stdout, stderr = run_command(train_cmd, log_file)

        if not success:
            log(f"Training FAILED for class: {cls}", log_file)
            continue

        # Dynamic check for raw checkpoint matching step_train
        raw_model_path = os.path.join(ADV_MODEL_CKPT_DIR, f"patchguard_{DATASET}_{cls}_pgd{args.step_train}_last_epoch.pth")

        final_model_path = os.path.join(ADV_MODEL_CKPT_DIR, f"patchguard_{DATASET}_{cls}.pth")

        if os.path.exists(raw_model_path):
            os.replace(raw_model_path, final_model_path)
            log(f"Training succeeded. Model weights saved to: {final_model_path}", log_file)
        else:
            log(f"Warning: Expected model weight file {raw_model_path} not found!", log_file)

        # Clear CUDA cache
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    log("\n" + "=" * 60, log_file)
    log("ADVERSARIAL MODEL TRAINING COMPLETED", log_file)
    log("=" * 60, log_file)

if __name__ == "__main__":
    main()
