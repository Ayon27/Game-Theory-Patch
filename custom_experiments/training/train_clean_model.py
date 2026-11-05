import os
import sys
import argparse

# Add core to path
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'core'))
import seed
from config import CLASSES, CLASS_PARTITIONS, DATASET, CLEAN_CKPT_DIR, DATASET_DIR, LOGS_DIR, BATCH_SIZE, EPOCHS, log, run_command

LOG_FILE = os.path.join(LOGS_DIR, "train_model1.log")

def parse_args():
    parser = argparse.ArgumentParser(description="Train clean (no adversarial training) PatchGuard models")
    parser.add_argument("--part", type=int, choices=sorted(CLASS_PARTITIONS), help=f"Partition index (1-{len(CLASS_PARTITIONS)}), each handles 2 classes.")
    parser.add_argument("--classes", type=str, nargs="+", help="Specific class names to train.")
    return parser.parse_args()

def main():
    args = parse_args()
    if args.classes:
        unknown = [c for c in args.classes if c not in CLASSES]
        if unknown:
            raise SystemExit(f"Unknown {DATASET} classes: {unknown}. Valid: {CLASSES}")
        target_classes, part_str = args.classes, "_".join(args.classes)
    elif args.part is not None:
        target_classes, part_str = CLASS_PARTITIONS[args.part], f"part{args.part}"
    else:
        target_classes, part_str = CLASSES, "all"
    log_file = LOG_FILE if part_str == "all" else os.path.join(LOGS_DIR, f"train_model1_{part_str}.log")

    os.makedirs(LOGS_DIR, exist_ok=True)

    # Clear log file each time train_model1 is run
    with open(log_file, "w") as f:
        f.write("")

    os.makedirs(CLEAN_CKPT_DIR, exist_ok=True)
    
    log("="*60, log_file)
    log(f"STARTING MODEL 1 TRAINING (CLEAN BASELINE) ON {DATASET.upper()} {part_str.upper()} (Batch Size: {BATCH_SIZE}, Epochs: {EPOCHS})", log_file)
    log("="*60, log_file)
    
    for cls in target_classes:
        log(f"\nTraining Class: {cls}", log_file)
        
        train_cmd = (
            f"python main.py --mode train --class_name {cls} --dataset {DATASET} "
            f"--dataset_dir {DATASET_DIR} --checkpoint_dir {CLEAN_CKPT_DIR}/ "
            f"--epochs {EPOCHS} --train_batch_size {BATCH_SIZE} --no_adv_train"
        )
        
        success, stdout, stderr = run_command(train_cmd, log_file)
        
        if not success:
            log(f"Training FAILED for class: {cls}", log_file)
            continue
            
        # main.py's default --step_train is 10, so the raw name contains "pgd10".
        # Saved as patchguard_<dataset>_<cls>.pth (the name main.py --mode test and the clean-model
        # attack scripts load; Project_Patch saved "_clean.pth", which none of them could find).
        raw_model_path = os.path.join(CLEAN_CKPT_DIR, f"patchguard_{DATASET}_{cls}_pgd10_last_epoch.pth")
        clean_model_path = os.path.join(CLEAN_CKPT_DIR, f"patchguard_{DATASET}_{cls}.pth")
        
        if os.path.exists(raw_model_path):
            os.replace(raw_model_path, clean_model_path)
            log(f"Training succeeded. Model weights saved to: {clean_model_path}", log_file)
        else:
            log(f"Warning: Expected model weight file {raw_model_path} not found!", log_file)
            
    log("\n" + "="*60, log_file)
    log("MODEL 1 TRAINING COMPLETED", log_file)
    log("="*60, log_file)

if __name__ == "__main__":
    main()
