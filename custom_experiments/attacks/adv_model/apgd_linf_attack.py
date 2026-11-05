import os
import sys
import re

# Add custom_experiments to path
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'core'))
import seed
from eval_utils import parse_auc, print_and_log_summary
from config import CLASSES, DATASET, ADV_MODEL_CKPT_DIR, LOGS_DIR, DATASET_DIR, CUSTOM_EXP_DIR, BATCH_SIZE, log, run_command

LOG_FILE = os.path.join(LOGS_DIR, "apgd_linf_attack_adv_model.log")
EVAL_CKPT_DIR = os.path.join(CUSTOM_EXP_DIR, "checkpoints_eval")


def main():
    os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
    with open(LOG_FILE, "w") as f:
        f.write("")

    os.makedirs(EVAL_CKPT_DIR, exist_ok=True)
    
    log("="*60, LOG_FILE)
    log(f"STARTING ADV MODEL ATTACK EVALUATION (APGD Linf) ({DATASET}) (Batch Size: {BATCH_SIZE})", LOG_FILE)
    log("="*60, LOG_FILE)
    
    results = {}
    
    for cls in CLASSES:
        log(f"\nEvaluating Class: {cls}", LOG_FILE)
        results[cls] = {}
        
        adv_model_path = os.path.join(ADV_MODEL_CKPT_DIR, f"patchguard_{DATASET}_{cls}.pth")
        
        if not os.path.exists(adv_model_path):
            log(f"Checkpoint for {cls} not found at {adv_model_path}. Skipping.", LOG_FILE)
            continue
            
        # Run clean evaluation
        clean_cmd = (
            f"python main.py --mode test --class_name {cls} --dataset {DATASET} "
            f"--dataset_dir {DATASET_DIR} --checkpoint_dir {ADV_MODEL_CKPT_DIR}/ --test_batch_size {BATCH_SIZE} --no_adv_test"
        )
        success, stdout, stderr = run_command(clean_cmd, LOG_FILE) # cwd is PATCHGUARD_DIR
        if success:
            img_auc, pix_auc = parse_auc(stdout)
            results[cls]["clean_img_auc"] = img_auc
            results[cls]["clean_pix_auc"] = pix_auc
            log(f"Clean Performance for {cls}: Image AUC={img_auc}, Pixel AUC={pix_auc}", LOG_FILE)
        else:
            log(f"Clean evaluation failed for {cls}", LOG_FILE)
            results[cls]["clean_img_auc"] = -1
            results[cls]["clean_pix_auc"] = -1
            
        # Run APGD Linf evaluation
        attack_cmd = (
            f"python core/test_custom_attack.py --save_exp_name adv_model --attack_type APGD_Linf --class_name {cls} --dataset {DATASET} "
            f"--dataset_dir {DATASET_DIR} --checkpoint_dir {ADV_MODEL_CKPT_DIR}/ "
            f"--test_batch_size {BATCH_SIZE} --epsilon_linf 8.0 --n_iter_linf 100 --n_restarts_linf 1"
        )
        success, stdout, stderr = run_command(attack_cmd, LOG_FILE, cwd=CUSTOM_EXP_DIR)
        if success:
            img_auc, pix_auc = parse_auc(stdout)
            results[cls]["adv_img_auc"] = img_auc
            results[cls]["adv_pix_auc"] = pix_auc
            log(f"APGD Linf Performance for {cls}: Image AUC={img_auc}, Pixel AUC={pix_auc}", LOG_FILE)
        else:
            log(f"APGD Linf evaluation failed for {cls}", LOG_FILE)
            results[cls]["adv_img_auc"] = -1
            results[cls]["adv_pix_auc"] = -1
            
    print_and_log_summary(
        results=results,
        report_title="ADV MODEL EVALUATION REPORT (CLEAN VS APGD Linf)",
        attack_name="PGD LINF",
        log_file=LOG_FILE
    )

if __name__ == "__main__":
    main()
