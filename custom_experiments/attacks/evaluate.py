import os
import sys
import argparse
import re

# Add custom_experiments/core to path
_core_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'core')
if _core_dir not in sys.path:
    sys.path.append(_core_dir)

import seed
from eval_utils import parse_auc, print_and_log_summary
from config import (CLASSES, CLASS_PARTITIONS, DATASET, DATASET_DIR, LOGS_DIR,
                    CUSTOM_EXP_DIR, BATCH_SIZE, TRADES_EPS_L2, get_ckpt_dir, log, run_command)

ATTACK_CHOICES = ["all", "clean", "pgd_linf", "apgd_linf", "apgd_l2", "apgd_l1", "pgd_l0"]
MODEL_CHOICES = ["trades", "trades_l2", "ramp", "clean", "clean_trades", "clean_ramp"]


def parse_args():
    parser = argparse.ArgumentParser(description="Unified Adversarial Attack Evaluation Suite")
    parser.add_argument("--model", type=str, default="trades",
                        help="Target model to evaluate: 'trades', 'trades_l2', 'ramp', or 'clean' (default: 'trades').")
    parser.add_argument("--eps_l2", "--eps", type=float, default=None, dest="eps_l2",
                        help="L2 epsilon of the model to evaluate")
    parser.add_argument("--attack", type=str, default="all", choices=ATTACK_CHOICES,
                        help="Attack to evaluate or 'all' for the full 5-attack suite (default: 'all').")
    parser.add_argument("--classes", type=str, nargs="+", help="Specific class names to evaluate.")
    parser.add_argument("--part", type=int, choices=sorted(CLASS_PARTITIONS),
                        help=f"Partition index (1-{len(CLASS_PARTITIONS)}).")
    parser.add_argument("--checkpoint_dir", type=str, default=None,
                        help="Override model checkpoint directory (default: resolved from --model).")
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE, help="Evaluation batch size.")
    parser.add_argument("--save_exp_name", type=str, default=None,
                        help="Subdirectory under saved_samples/ (default: resolved from --model).")
    parser.add_argument("--log_file", type=str, default=None, help="Custom log file path.")
    return parser.parse_args()


def resolve_model_info(model_arg, custom_ckpt_dir=None, custom_save_name=None, eps_l2=None):
    if custom_ckpt_dir:
        ckpt_dir = custom_ckpt_dir
        tag = custom_save_name or "custom_model"
        title = f"CUSTOM MODEL ({ckpt_dir})"
    elif "trades_l2" in model_arg or model_arg == "trades-l2":
        eps_val = float(eps_l2) if eps_l2 is not None else TRADES_EPS_L2
        ckpt_dir = get_ckpt_dir("adversarial", "trades_l2", eps=eps_val)
        tag = f"trades_l2_eps{eps_val:.1f}_model"
        title = f"ADVERSARIAL (TRADES L2 EPS{eps_val:.1f}) MODEL"
    elif model_arg in ["trades", "trades_linf", "trades-linf"]:
        ckpt_dir = get_ckpt_dir("adversarial", "trades")
        tag = "adv_model"
        title = "ADVERSARIAL (TRADES LINF) MODEL"
    elif model_arg == "ramp":
        ckpt_dir = get_ckpt_dir("adversarial", "ramp")
        tag = "ramp_model"
        title = "PURE OG RAMP MODEL"
    elif model_arg in ["clean", "clean_trades"]:
        ckpt_dir = get_ckpt_dir("clean", "trades")
        tag = "clean_model"
        title = "CLEAN BASELINE MODEL (TRADES)"
    elif model_arg == "clean_ramp":
        ckpt_dir = get_ckpt_dir("clean", "ramp")
        tag = "clean_model_ramp"
        title = "CLEAN BASELINE MODEL (RAMP)"
    else:
        raise ValueError(f"Unknown model argument: {model_arg}")

    return ckpt_dir, tag, title


def run_clean_eval(cls, ckpt_dir, batch_size, log_file):
    cmd = (
        f"python main.py --mode test --class_name {cls} --dataset {DATASET} "
        f"--dataset_dir {DATASET_DIR} --checkpoint_dir {ckpt_dir}/ "
        f"--test_batch_size {batch_size} --no_adv_test"
    )
    success, stdout, _ = run_command(cmd, log_file)
    if success:
        return parse_auc(stdout)
    return -1.0, -1.0


def run_single_attack(attack_name, cls, ckpt_dir, batch_size, exp_tag, log_file):
    if attack_name == "pgd_linf":
        cmd = (
            f"python main.py --mode test --class_name {cls} --dataset {DATASET} "
            f"--dataset_dir {DATASET_DIR} --checkpoint_dir {ckpt_dir}/ "
            f"--test_batch_size {batch_size} --step_test 1000 --epsilon_test 8"
        )
        success, stdout, _ = run_command(cmd, log_file)
    elif attack_name == "apgd_linf":
        cmd = (
            f"python core/test_custom_attack.py --save_exp_name {exp_tag} --attack_type APGD_Linf "
            f"--class_name {cls} --dataset {DATASET} --dataset_dir {DATASET_DIR} "
            f"--checkpoint_dir {ckpt_dir}/ --test_batch_size {batch_size} "
            f"--epsilon_linf 8.0 --n_iter_linf 100 --n_restarts_linf 1"
        )
        success, stdout, _ = run_command(cmd, log_file, cwd=CUSTOM_EXP_DIR)
    elif attack_name == "apgd_l2":
        cmd = (
            f"python core/test_custom_attack.py --save_exp_name {exp_tag} --attack_type APGD_L2 "
            f"--class_name {cls} --dataset {DATASET} --dataset_dir {DATASET_DIR} "
            f"--checkpoint_dir {ckpt_dir}/ --test_batch_size {batch_size} "
            f"--epsilon_l2 1.5 --n_iter_l2 100 --n_restarts 1"
        )
        success, stdout, _ = run_command(cmd, log_file, cwd=CUSTOM_EXP_DIR)
    elif attack_name == "apgd_l1":
        cmd = (
            f"python core/test_custom_attack.py --save_exp_name {exp_tag} --attack_type APGD_L1 "
            f"--class_name {cls} --dataset {DATASET} --dataset_dir {DATASET_DIR} "
            f"--checkpoint_dir {ckpt_dir}/ --test_batch_size {batch_size} "
            f"--epsilon_l1 75 --n_iter_l1 100 --n_restarts 1"
        )
        success, stdout, _ = run_command(cmd, log_file, cwd=CUSTOM_EXP_DIR)
    elif attack_name == "pgd_l0":
        cmd = (
            f"python core/test_custom_attack.py --save_exp_name {exp_tag} --attack_type PGD_L0 "
            f"--class_name {cls} --dataset {DATASET} --dataset_dir {DATASET_DIR} "
            f"--checkpoint_dir {ckpt_dir}/ --test_batch_size {batch_size} "
            f"--sparsity 200 --num_steps_l0 100 --step_size_l0 20.0 --n_restarts 10"
        )
        success, stdout, _ = run_command(cmd, log_file, cwd=CUSTOM_EXP_DIR)
    else:
        raise ValueError(f"Unknown attack: {attack_name}")

    if success:
        return parse_auc(stdout)
    return -1.0, -1.0


def evaluate_attack_suite(target_attacks, target_classes, ckpt_dir, exp_tag, model_title, batch_size, base_log_file):
    attack_display_names = {
        "pgd_linf": "PGD Linf (1000 steps)",
        "apgd_linf": "APGD Linf (100 steps)",
        "apgd_l2": "APGD L2 (100 steps)",
        "apgd_l1": "APGD L1 (100 steps)",
        "pgd_l0": "PGD L0 (100 steps)"
    }

    # First evaluate clean performance once per class
    clean_results = {}
    log("\n" + "=" * 60, base_log_file)
    log(f"EVALUATING CLEAN BASELINE PERFORMANCE ({model_title})", base_log_file)
    log("=" * 60, base_log_file)

    for cls in target_classes:
        model_path = os.path.join(ckpt_dir, f"patchguard_{DATASET}_{cls}.pth")
        if not os.path.exists(model_path) and os.path.exists(ckpt_dir):
            candidates = [f for f in os.listdir(ckpt_dir) if f.startswith(f"patchguard_{DATASET}_{cls}") and f.endswith(".pth")]
            if candidates:
                model_path = os.path.join(ckpt_dir, sorted(candidates)[0])
        if not os.path.exists(model_path):
            log(f"Checkpoint for {cls} NOT FOUND at {model_path}. Skipping.", base_log_file)
            continue
        c_img, c_pix = run_clean_eval(cls, ckpt_dir, batch_size, base_log_file)
        clean_results[cls] = {"clean_img_auc": c_img, "clean_pix_auc": c_pix}
        log(f"Clean Performance for {cls}: Image AUC={c_img:.4f}, Pixel AUC={c_pix:.4f}", base_log_file)

    if target_attacks == ["clean"]:
        # Only clean evaluation was requested
        return clean_results

    # Now evaluate each requested attack
    for atk in target_attacks:
        if atk == "clean":
            continue
        atk_display = attack_display_names.get(atk, atk)
        atk_log_file = os.path.join(LOGS_DIR, f"{atk}_attack_{exp_tag}_{target_classes[0] if len(target_classes)==1 else 'suite'}.log")
        os.makedirs(os.path.dirname(atk_log_file), exist_ok=True)
        with open(atk_log_file, "w") as f:
            f.write("")

        log("\n" + "=" * 60, atk_log_file)
        log(f"STARTING EVALUATION: {model_title} VS {atk_display.upper()}", atk_log_file)
        log("=" * 60, atk_log_file)

        results = {}
        for cls in target_classes:
            if cls not in clean_results or clean_results[cls]["clean_img_auc"] < 0:
                continue
            log(f"\nEvaluating Class: {cls} against {atk_display}", atk_log_file)
            adv_img, adv_pix = run_single_attack(atk, cls, ckpt_dir, batch_size, exp_tag, atk_log_file)

            results[cls] = {
                "clean_img_auc": clean_results[cls]["clean_img_auc"],
                "clean_pix_auc": clean_results[cls]["clean_pix_auc"],
                "adv_img_auc": adv_img,
                "adv_pix_auc": adv_pix
            }
            log(f"{atk_display} Performance for {cls}: Image AUC={adv_img:.4f}, Pixel AUC={adv_pix:.4f}", atk_log_file)

        print_and_log_summary(
            results=results,
            report_title=f"{model_title} REPORT (CLEAN VS {atk_display.upper()})",
            attack_name=atk_display,
            log_file=atk_log_file
        )


def main():
    args = parse_args()

    # Determine classes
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

    ckpt_dir, exp_tag, model_title = resolve_model_info(args.model, args.checkpoint_dir, args.save_exp_name, args.eps_l2)

    if args.log_file:
        base_log_file = args.log_file
    else:
        base_log_file = os.path.join(LOGS_DIR, f"eval_{exp_tag}_{part_str}.log")

    os.makedirs(os.path.dirname(os.path.abspath(base_log_file)), exist_ok=True)
    with open(base_log_file, "w") as f:
        f.write("")

    # Determine attacks to run
    if args.attack == "all":
        attacks_to_run = ["pgd_linf", "apgd_linf", "apgd_l2", "apgd_l1", "pgd_l0"]
    else:
        attacks_to_run = [args.attack]

    log("=" * 60, base_log_file)
    log(f"STARTING UNIFIED EVALUATION SUITE", base_log_file)
    log(f"Model: {model_title}", base_log_file)
    log(f"Checkpoint Dir: {ckpt_dir}", base_log_file)
    log(f"Classes: {target_classes}", base_log_file)
    log(f"Attacks: {attacks_to_run}", base_log_file)
    log("=" * 60, base_log_file)

    evaluate_attack_suite(
        attacks_to_run, target_classes, ckpt_dir, exp_tag, model_title,
        args.batch_size, base_log_file
    )

    log("\n" + "=" * 60, base_log_file)
    log(f"EVALUATION SUITE COMPLETED", base_log_file)
    log("=" * 60, base_log_file)


if __name__ == "__main__":
    main()

