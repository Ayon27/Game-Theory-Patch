import os
import sys
import re

# Add custom_experiments to path (before importing seed/eval_utils, which live in core/)
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'core'))
import seed
from eval_utils import parse_auc, print_and_log_summary
from config import CLASSES, DATASET, ADV_MODEL_CKPT_DIR, DATASET_DIR, LOGS_DIR, CUSTOM_EXP_DIR, BATCH_SIZE, log, run_command

LOG_FILE = os.path.join(LOGS_DIR, "attack_adv_model_linf.log")


def main():
    os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
    with open(LOG_FILE, "w") as f:
        f.write("")

    os.makedirs(ADV_MODEL_CKPT_DIR, exist_ok=True)
    
    log("="*60, LOG_FILE)
    log(f"STARTING ADVERSARIAL MODEL ATTACK EVALUATION (PGD LINF) ({DATASET}) (Batch Size: {BATCH_SIZE})", LOG_FILE)
    log("="*60, LOG_FILE)
    
    results = {}
    
    for cls in CLASSES:
        log(f"\nEvaluating Class: {cls}", LOG_FILE)
        results[cls] = {}
        
        # Check if Adversarial Model checkpoint file exists
        model_filename = f"patchguard_{DATASET}_{cls}.pth"
        model_path = os.path.join(ADV_MODEL_CKPT_DIR, model_filename)
            
        if not os.path.exists(model_path):
            log(f"Checkpoint for {cls} not found. Skipping evaluation.", LOG_FILE)
            continue
                
        # Run clean evaluation
        clean_cmd = (
            f"python main.py --mode test --class_name {cls} --dataset {DATASET} "
            f"--dataset_dir {DATASET_DIR} --checkpoint_dir {ADV_MODEL_CKPT_DIR}/ --test_batch_size {BATCH_SIZE} --no_adv_test"
        )
        success, stdout, stderr = run_command(clean_cmd, LOG_FILE)
        if success:
            img_auc, pix_auc = parse_auc(stdout)
            results[cls]["clean_img_auc"] = img_auc
            results[cls]["clean_pix_auc"] = pix_auc
            log(f"Clean Performance for {cls}: Image AUC={img_auc}, Pixel AUC={pix_auc}", LOG_FILE)
        else:
            log(f"Clean evaluation failed for {cls}", LOG_FILE)
            results[cls]["clean_img_auc"] = -1
            results[cls]["clean_pix_auc"] = -1
            
        # Run PGD Linf evaluation (1000 steps, eps 8/255)
        # Note: we omit --no_adv_test to run adversarial evaluation
        pgd_cmd = (
            f"python main.py --mode test --class_name {cls} --dataset {DATASET} "
            f"--dataset_dir {DATASET_DIR} --checkpoint_dir {ADV_MODEL_CKPT_DIR}/ "
            f"--test_batch_size {BATCH_SIZE} --step_test 1000 --epsilon_test 8"
        )
        success, stdout, stderr = run_command(pgd_cmd, LOG_FILE)
        if success:
            img_auc, pix_auc = parse_auc(stdout)
            results[cls]["pgd_img_auc"] = img_auc
            results[cls]["pgd_pix_auc"] = pix_auc
            log(f"PGD Linf Performance for {cls}: Image AUC={img_auc}, Pixel AUC={pix_auc}", LOG_FILE)
        else:
            log(f"PGD evaluation failed for {cls}", LOG_FILE)
            results[cls]["pgd_img_auc"] = -1
            results[cls]["pgd_pix_auc"] = -1
            
    # Print and log final summary table
    log("\n" + "="*60, LOG_FILE)
    log("ADVERSARIAL MODEL EVALUATION REPORT (CLEAN VS PGD LINF)", LOG_FILE)
    log("="*60, LOG_FILE)
    
    header = f"| {'Class':<15} | {'Clean Image AUC':<15} | {'Clean Pixel AUC':<15} | {'PGD Image AUC':<15} | {'PGD Pixel AUC':<15} |"
    divider = "|-" + "-|-" * 4 + "-|"
    
    log(header, LOG_FILE)
    log(divider, LOG_FILE)
    
    total_clean_img, total_clean_pix = 0.0, 0.0
    total_pgd_img, total_pgd_pix = 0.0, 0.0
    valid_count = 0
    
    for cls in CLASSES:
        if cls in results and "clean_img_auc" in results[cls]:
            res = results[cls]
            c_img = res.get("clean_img_auc")
            c_pix = res.get("clean_pix_auc")
            p_img = res.get("pgd_img_auc")
            p_pix = res.get("pgd_pix_auc")
            
            c_img_str = f"{c_img:.4f}" if c_img is not None and c_img >= 0 else "N/A"
            c_pix_str = f"{c_pix:.4f}" if c_pix is not None and c_pix >= 0 else "N/A"
            p_img_str = f"{p_img:.4f}" if p_img is not None and p_img >= 0 else "N/A"
            p_pix_str = f"{p_pix:.4f}" if p_pix is not None and p_pix >= 0 else "N/A"
            
            log(f"| {cls:<15} | {c_img_str:<15} | {c_pix_str:<15} | {p_img_str:<15} | {p_pix_str:<15} |", LOG_FILE)
            
            if c_img is not None and c_img >= 0:
                total_clean_img += c_img
                total_clean_pix += c_pix
                total_pgd_img += p_img
                total_pgd_pix += p_pix
                valid_count += 1
                
    if valid_count > 0:
        avg_c_img = total_clean_img / valid_count
        avg_c_pix = total_clean_pix / valid_count
        avg_p_img = total_pgd_img / valid_count
        avg_p_pix = total_pgd_pix / valid_count
        
        log(divider, LOG_FILE)
        log(f"| {'Average':<15} | {avg_c_img:<15.4f} | {avg_c_pix:<15.4f} | {avg_p_img:<15.4f} | {avg_p_pix:<15.4f} |", LOG_FILE)
        
    log("="*60, LOG_FILE)
    log("ADVERSARIAL MODEL EVALUATION COMPLETED", LOG_FILE)
    log("="*60, LOG_FILE)

if __name__ == "__main__":
    main()
