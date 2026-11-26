import seed
import os
import subprocess
import datetime
import sys
import re

# Directory configurations loaded from project root .env (single source of truth)
WORKSPACE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PATCHGUARD_DIR = os.path.join(WORKSPACE_DIR, "patchguard")
CUSTOM_EXP_DIR = os.path.join(WORKSPACE_DIR, "custom_experiments")
RESULTS_DIR    = os.path.join(WORKSPACE_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

def _load_project_env(env_path):
    env = {}
    if not os.path.isfile(env_path):
        return env
    with open(env_path, encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip().strip('"').strip("'")
    return env

_ENV = _load_project_env(os.path.join(WORKSPACE_DIR, ".env"))
DATA_ROOT         = _ENV.get("DATA_DIR", os.path.join(WORKSPACE_DIR, "data"))
WORK_PROJECT_DIR  = _ENV.get("OUTPUT_DIR", WORKSPACE_DIR)
CKPT_ROOT         = _ENV.get("CHECKPOINTS_DIR", os.path.join(CUSTOM_EXP_DIR, "checkpoints"))
SAVED_SAMPLES_DIR = _ENV.get("SAVED_SAMPLES_DIR", os.path.join(CUSTOM_EXP_DIR, "saved_samples"))
LOGS_ROOT         = _ENV.get("LOGS_DIR", os.path.join(WORKSPACE_DIR, "logs"))

# Dataset selection: PP_DATASET=visa (default) or PP_DATASET=mvtec.
# PP_DATASET_DIR overrides the dataset root (default: <DATA_DIR>/<VisA|MVTec> from .env).
DATASET = os.environ.get("PP_DATASET", "visa").lower()
_DATASET_FOLDERS = {"visa": "VisA", "mvtec": "MVTec"}
if DATASET not in _DATASET_FOLDERS:
    raise ValueError(f"PP_DATASET must be one of {list(_DATASET_FOLDERS)}, got '{DATASET}'")

DATASET_DIR = os.environ.get("PP_DATASET_DIR", os.path.join(DATA_ROOT, _DATASET_FOLDERS[DATASET]))

# Logs are kept per dataset under LOGS_DIR from .env.
LOGS_DIR = os.path.join(LOGS_ROOT, "custom_experiments", DATASET)
# Centralized settings
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", 64))
EPOCHS = 300

# TRADES hyperparameters
TRADES_BETA = 6.0
TRADES_EPS_LINF = float(os.environ.get("EPS_LINF", 8.0))
TRADES_EPS_L2 = float(os.environ.get("EPS_L2", 2.0))

# RAMP hyperparameters
RAMP_EPS_L1 = float(os.environ.get("RAMP_EPS_L1", 75.0))
RAMP_LAMBDA_LP = float(os.environ.get("RAMP_LAMBDA_LP", 1.5))
RAMP_GP_ALPHA = float(os.environ.get("RAMP_GP_ALPHA", 0.5))
RAMP_STEP_TRAIN = int(os.environ.get("RAMP_STEP_TRAIN", 10))

# Checkpoint root and structured hierarchy:
#   checkpoints/adversarial/trades       (Linf)
#   checkpoints/adversarial/trades_l2_eps<eps>    (L2)
#   checkpoints/adversarial/ramp
#   checkpoints/clean/trades
#   checkpoints/clean/ramp
CKPT_DIR = CKPT_ROOT

def get_ckpt_dir(mode="adversarial", method="trades", eps=None):
    """
    Get structured checkpoint directory:
      mode: 'adversarial' (or 'adv') vs 'clean'
      method: 'trades', 'trades_l2', 'trades_linf', 'ramp', or custom tag
      eps: float perturbation budget (e.g. 1.5, 2.0, 3.0) to dynamically set directory name
    """
    m_mode = "adversarial" if "adv" in mode.lower() else "clean"
    meth_lower = method.lower()
    if "ramp" in meth_lower:
        m_meth = "ramp"
    elif "l2" in meth_lower:
        target_eps = float(eps) if eps is not None else TRADES_EPS_L2
        m_meth = f"trades_l2_eps{target_eps:.1f}"
    elif "clean" in meth_lower:
        m_meth = "trades"
    else:
        if "eps" in meth_lower:
            m_meth = meth_lower
        else:
            m_meth = "trades"
    path = os.path.join(CKPT_DIR, m_mode, m_meth)
    os.makedirs(path, exist_ok=True)
    return path

ADV_TRADES_CKPT_DIR        = os.path.join(CKPT_DIR, "adversarial", "trades")
ADV_TRADES_L2_CKPT_DIR     = os.path.join(CKPT_DIR, "adversarial", f"trades_l2_eps{TRADES_EPS_L2:.1f}")
ADV_RAMP_CKPT_DIR          = os.path.join(CKPT_DIR, "adversarial", "ramp")
CLEAN_TRADES_CKPT_DIR      = os.path.join(CKPT_DIR, "clean", "trades")
CLEAN_RAMP_CKPT_DIR        = os.path.join(CKPT_DIR, "clean", "ramp")

# Backward-compatibility aliases:
ADV_MODEL_CKPT_DIR  = ADV_TRADES_CKPT_DIR
RAMP_MODEL_CKPT_DIR = ADV_RAMP_CKPT_DIR
CLEAN_CKPT_DIR      = CLEAN_TRADES_CKPT_DIR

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
_ALL_CLASSES = VISA_CLASSES if DATASET == "visa" else MVTEC_CLASSES

# PP_CLASSES restricts every attack/eval script to a subset (space- or comma-separated),
# so one SLURM job can run the whole pipeline for a single class. Empty = all classes.
_requested = os.environ.get("PP_CLASSES", "").replace(",", " ").split()
if _requested:
    unknown = [c for c in _requested if c not in _ALL_CLASSES]
    if unknown:
        raise ValueError(f"PP_CLASSES has unknown {DATASET} classes: {unknown}. Valid: {_ALL_CLASSES}")
    CLASSES = [c for c in _ALL_CLASSES if c in _requested]  # keep canonical order
else:
    CLASSES = _ALL_CLASSES

# Partitions of 2 classes each (VisA: the same 6 partitions as Project_Patch; MVTec: 8, the last has 1)
CLASS_PARTITIONS = {i // 2 + 1: _ALL_CLASSES[i:i + 2] for i in range(0, len(_ALL_CLASSES), 2)}

def log(message, log_file):
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    formatted = f"[{timestamp}] {message}"
    print(formatted)
    if log_file:
        with open(log_file, "a") as f:
            f.write(formatted + "\n")

def run_command(cmd, log_file, cwd=PATCHGUARD_DIR):
    log(f"Running command: {cmd}", log_file)
    python_bin = sys.executable
    if cmd.startswith("python "):
        cmd = f"{python_bin} " + cmd[7:]
    full_cmd = cmd
    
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
                epoch_match = re.search(r"(?:RAMP\s+)?Epochs:\s*\d+%\s*\|.*\|\s*(\d+)/(\d+)", sub_line)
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
                      or "RAMP training" in sub_line or "[WARNING]" in sub_line):
                    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    with open(log_file, "a") as f:
                        f.write(f"[{timestamp}] {sub_line}\n")
        
    process.stdout.close()
    return_code = process.wait()
    
    stdout_content = "".join(stdout_lines)
    
    if return_code != 0:
        log(f"Command failed with exit code {return_code}", log_file)
        err_lines = [l for l in stdout_lines if any(k in l for k in ("Error", "Exception", "Traceback", "No such file"))]
        if err_lines and log_file:
            with open(log_file, "a") as f:
                f.write("--- Error Diagnostics ---\n" + "".join(err_lines[-10:]) + "-------------------------\n")
        return False, stdout_content, ""
            
    return True, stdout_content, ""
