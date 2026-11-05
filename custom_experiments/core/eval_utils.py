import re
from config import CLASSES, log

def parse_auc(stdout_text, log_file=None):
    image_auc, pixel_auc = None, None
    try:
        # Support both ASCII '|' and Unicode '│' box characters
        image_matches = re.findall(r"Image-level AUC\s*[|│]\s*([0-9.]+)", stdout_text)
        pixel_matches = re.findall(r"Pixel-level AUC\s*[|│]\s*([0-9.]+)", stdout_text)
        if image_matches:
            image_auc = float(image_matches[-1])
        if pixel_matches:
            pixel_auc = float(pixel_matches[-1])
    except Exception as e:
        if log_file:
            log(f"Failed to parse AUC scores: {e}", log_file)
        else:
            print(f"Failed to parse AUC scores: {e}")
    return image_auc, pixel_auc


def print_and_log_summary(results, report_title, attack_name, log_file):
    # Print and log final summary table
    log("\n" + "="*60, log_file)
    log(report_title, log_file)
    log("="*60, log_file)
    
    header = f"| {'Class':<15} | {'Clean Image AUC':<15} | {'Clean Pixel AUC':<15} | {attack_name + ' Image AUC':<19} | {attack_name + ' Pixel AUC':<19} |"
    divider = "|-" + "-|-" * 4 + "-|"
    
    log(header, log_file)
    log(divider, log_file)
    
    total_clean_img, total_clean_pix = 0.0, 0.0
    total_adv_img, total_adv_pix = 0.0, 0.0
    valid_count = 0
    
    for cls in CLASSES:
        if cls in results and "clean_img_auc" in results[cls]:
            res = results[cls]
            c_img = res.get("clean_img_auc")
            c_pix = res.get("clean_pix_auc")
            a_img = res.get("adv_img_auc")
            a_pix = res.get("adv_pix_auc")
            
            c_img_str = f"{c_img:.4f}" if c_img is not None and c_img >= 0 else "N/A"
            c_pix_str = f"{c_pix:.4f}" if c_pix is not None and c_pix >= 0 else "N/A"
            a_img_str = f"{a_img:.4f}" if a_img is not None and a_img >= 0 else "N/A"
            a_pix_str = f"{a_pix:.4f}" if a_pix is not None and a_pix >= 0 else "N/A"
            
            log(f"| {cls:<15} | {c_img_str:<15} | {c_pix_str:<15} | {a_img_str:<19} | {a_pix_str:<19} |", log_file)
            
            if c_img is not None and c_img >= 0:
                total_clean_img += c_img
                total_clean_pix += c_pix
                total_adv_img += a_img
                total_adv_pix += a_pix
                valid_count += 1
                
    if valid_count > 0:
        avg_c_img = total_clean_img / valid_count
        avg_c_pix = total_clean_pix / valid_count
        avg_a_img = total_adv_img / valid_count
        avg_a_pix = total_adv_pix / valid_count
        
        log(divider, log_file)
        log(f"| {'Average':<15} | {avg_c_img:<15.4f} | {avg_c_pix:<15.4f} | {avg_a_img:<19.4f} | {avg_a_pix:<19.4f} |", log_file)
        
    log("="*60, log_file)
    log("EVALUATION COMPLETED", log_file)
    log("="*60, log_file)
