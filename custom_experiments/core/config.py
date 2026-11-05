import seed
import os
import subprocess
import datetime
import sys
import re

# Directory configurations (relative to this repository, not hardcoded to Project_Patch)
WORKSPACE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PATCHGUARD_DIR = os.path.join(WORKSPACE_DIR, "patchguard")
CUSTOM_EXP_DIR = os.path.join(WORKSPACE_DIR, "custom_experiments")

# Dataset selection: PP_DATASET=visa (default) or PP_DATASET=mvtec.
# PP_DATASET_DIR overrides the dataset root (default: patchguard/data/VisA or patchguard/data/MVTec,
# the layout written by patchguard/download_data.py when run from patchguard/).
DATASET = os.environ.get("PP_DATASET", "visa").lower()
_DATASET_FOLDERS = {"visa": "VisA", "mvtec": "MVTec"}
if DATASET not in _DATASET_FOLDERS:
    raise ValueError(f"PP_DATASET must be one of {list(_DATASET_FOLDERS)}, got '{DATASET}'")
DATASET_DIR = os.environ.get("PP_DATASET_DIR", os.path.join(PATCHGUARD_DIR, "data", _DATASET_FOLDERS[DATASET]))

# Logs are kept per dataset so VisA and MVTec runs do not overwrite each other.
LOGS_DIR = os.path.join(CUSTOM_EXP_DIR, "logs", DATASET)
# Checkpoint file names already contain the dataset (patchguard_<dataset>_<class>.pth).
CLEAN_CKPT_DIR = os.path.join(CUSTOM_EXP_DIR, "checkpoints/clean_model")
ADV_MODEL_CKPT_DIR = os.path.join(CUSTOM_EXP_DIR, "checkpoints/adversarial_model")

# Centralized settings
BATCH_SIZE = 128
EPOCHS = 300

# TRADES robust-term weight used by the adversarial training driver
TRADES_BETA = 6.0

# Dataset classes
VISA_CLASSES = [
    "candle", "capsules", 
    "cashew", "chewinggum", 
    "fryum", "macaroni1", 
    "macaroni2", "pcb1", 
    "pcb2","pcb3", 
    "pcb4", "pipe_fryum"
]
MVTEC_CLASSES = [
    "bottle", "cable", "capsule", "carpet", "grid",
    "hazelnut", "leather", "metal_nut", "pill", "screw",
    "tile", "toothbrush", "transistor", "wood", "zipper"
]
CLASSES = VISA_CLASSES if DATASET == "visa" else MVTEC_CLASSES

# Partitions of 2 classes each (VisA: the same 6 partitions as Project_Patch; MVTec: 8, the last has 1)
CLASS_PARTITIONS = {i // 2 + 1: CLASSES[i:i + 2] for i in range(0, len(CLASSES), 2)}

def log(message, log_file):
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    formatted = f"[{timestamp}] {message}"
    print(formatted)
    if log_file:
        with open(log_file, "a") as f:
            f.write(formatted + "\n")

def run_command(cmd, log_file, cwd=PATCHGUARD_DIR):
    log(f"Running command: {cmd}", log_file)
    full_cmd = f"module load conda/latest && conda activate torch311 && {cmd}"
    
    process = subprocess.Popen(
        full_cmd, 
        shell=True, 
        cwd=cwd, 
        stdout=subprocess.PIPE, 
        stderr=subprocess.STDOUT, 
        text=True, 
        executable='/bin/bash',
        bufsize=1
    )
    
    stdout_lines = []
    last_logged_epoch = -1
    
    for line in iter(process.stdout.readline, ''):
        sys.stdout.write(line)
        sys.stdout.flush()
        stdout_lines.append(line)
        
        # Filter log writes to include only key messages
        if log_file:
            # tqdm overwrites using \r, so split to parse internal updates
            sub_lines = line.replace('\n', '').split('\r')
            for sub_line in sub_lines:
                sub_line = sub_line.strip()
                if not sub_line:
                    continue
                
                # Check for Epochs progress
                epoch_match = re.search(r"Epochs:\s*\d+%\s*\|.*\|\s*(\d+)/(\d+)", sub_line)
                if epoch_match:
                    current_epoch = int(epoch_match.group(1))
                    total_epochs = int(epoch_match.group(2))
                    
                    # Try to extract the loss from tqdm postfix
                    loss_match = re.search(r"loss=([0-9.e-]+)", sub_line)
                    loss = loss_match.group(1) if loss_match else "N/A"
                    
                    if current_epoch != last_logged_epoch and current_epoch > 0:
                        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        with open(log_file, "a") as f:
                            f.write(f"[{timestamp}] Epoch {current_epoch}/{total_epochs} - Loss: {loss}\n")
                        last_logged_epoch = current_epoch
                        
                # Log other crucial lifecycle milestones
                elif ("Dataloaders for dataset" in sub_line or "Model saved to" in sub_line
                      or "Model loaded from" in sub_line or "TRADES training" in sub_line
                      or "[WARNING]" in sub_line):
                    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    with open(log_file, "a") as f:
                        f.write(f"[{timestamp}] {sub_line}\n")
        
    process.stdout.close()
    return_code = process.wait()
    
    stdout_content = "".join(stdout_lines)
    
    if return_code != 0:
        log(f"Command failed with exit code {return_code}", log_file)
        return False, stdout_content, ""
            
    return True, stdout_content, ""
