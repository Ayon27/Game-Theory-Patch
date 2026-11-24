#!/usr/bin/env python3
"""
generate_results_csv.py

Aggregates evaluation results across classes and attacks from custom_experiments/logs/<dataset>/
or logs/slurm/ and generates the standardized 3-table CSV report:
  1. CLEAN MODEL EVALUATION RESULTS (<Dataset>)
  2. ADVERSARIAL MODEL (<Method>) EVALUATION RESULTS (<Dataset>)
  3. COMPARISON SUMMARY (<Method> vs CLEAN MODEL)

Usage:
  python utils/generate_results_csv.py --model trades_l2 --dataset visa
  python utils/generate_results_csv.py --model trades --dataset visa --out results/results_visa_trades.csv
"""

import os
import sys
import re
import argparse
from collections import defaultdict

# Add core to sys.path
_workspace = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_core_dir = os.path.join(_workspace, "custom_experiments", "core")
if _core_dir not in sys.path:
    sys.path.append(_core_dir)

from config import CLASSES, DATASET, LOGS_DIR, CUSTOM_EXP_DIR, RESULTS_DIR, TRADES_EPS_L2

ATTACK_KEYS = ["pgd_linf", "apgd_linf", "apgd_l2", "apgd_l1", "pgd_l0"]
ATTACK_COLUMNS = [
    ("PGD Linf (1000) Image AUC", "PGD Linf (1000) Pixel AUC"),
    ("APGD Linf (100) Image AUC", "APGD Linf (100) Pixel AUC"),
    ("APGD L2 (100) Image AUC", "APGD L2 (100) Pixel AUC"),
    ("APGD L1 (100) Image AUC", "APGD L1 (100) Pixel AUC"),
    ("PGD L0 (100) Image AUC", "PGD L0 (100) Pixel AUC"),
]
METRIC_DISPLAY_NAMES = [
    ("Clean (No Attack)", "clean"),
    ("PGD Linf (1000 steps)", "pgd_linf"),
    ("APGD Linf (100 steps)", "apgd_linf"),
    ("APGD L2 (100 steps)", "apgd_l2"),
    ("APGD L1 (100 steps)", "apgd_l1"),
    ("PGD L0 (100 steps)", "pgd_l0"),
]


def parse_clean_from_log(text):
    """Parse clean image/pixel AUC from evaluation text."""
    clean_data = {}
    for match in re.finditer(r"Clean Performance for (\w+): Image AUC=([0-9.]+), Pixel AUC=([0-9.]+)", text):
        cls, img, pix = match.group(1), float(match.group(2)), float(match.group(3))
        clean_data[cls] = (img, pix)
    return clean_data


def parse_attack_from_log(text):
    """Parse attack performance: (cls, attack_name) -> (img_auc, pix_auc)."""
    results = defaultdict(dict)
    # Match patterns like: "APGD L2 Performance for candle: Image AUC=0.9473, Pixel AUC=0.4648"
    pattern = r"([A-Za-z0-9_\s]+(?:Linf|L2|L1|L0)[A-Za-z0-9_\s\(\)]*)\s+Performance for (\w+):\s*Image AUC=([0-9.]+),\s*Pixel AUC=([0-9.]+)"
    for match in re.finditer(pattern, text):
        atk_raw, cls, img, pix = match.group(1).strip(), match.group(2).strip(), float(match.group(3)), float(match.group(4))
        atk_lower = atk_raw.lower()
        if "apgd linf" in atk_lower or "apgd_linf" in atk_lower:
            key = "apgd_linf"
        elif "pgd linf" in atk_lower or "pgd_linf" in atk_lower:
            key = "pgd_linf"
        elif "apgd l2" in atk_lower or "apgd_l2" in atk_lower:
            key = "apgd_l2"
        elif "apgd l1" in atk_lower or "apgd_l1" in atk_lower:
            key = "apgd_l1"
        elif "pgd l0" in atk_lower or "pgd_l0" in atk_lower:
            key = "pgd_l0"
        else:
            continue
        results[cls][key] = (img, pix)
    return results


def collect_results_for_model(model_tag, dataset="visa"):
    """
    Search log files in custom_experiments/logs/<dataset>/ and logs/slurm/
    for model evaluation outputs.
    """
    dataset_logs_dir = os.path.join(CUSTOM_EXP_DIR, "logs", dataset)
    slurm_logs_dir = os.path.join(_workspace, "logs", "slurm")

    combined_text = ""

    # 1. Read files in custom_experiments/logs/<dataset>/ matching model_tag
    if os.path.exists(dataset_logs_dir):
        for fname in sorted(os.listdir(dataset_logs_dir)):
            if model_tag in fname:
                filepath = os.path.join(dataset_logs_dir, fname)
                try:
                    with open(filepath, "r", errors="ignore") as f:
                        combined_text += "\n" + f.read()
                except Exception:
                    pass

    # 2. Read slurm output files matching model_tag
    if os.path.exists(slurm_logs_dir):
        for fname in sorted(os.listdir(slurm_logs_dir)):
            if fname.endswith(".out") and model_tag in fname:
                filepath = os.path.join(slurm_logs_dir, fname)
                try:
                    with open(filepath, "r", errors="ignore") as f:
                        combined_text += "\n" + f.read()
                except Exception:
                    pass

    clean_data = parse_clean_from_log(combined_text)
    attack_data = parse_attack_from_log(combined_text)

    return clean_data, attack_data


def format_table(header, rows, avg_row=None):
    lines = [",".join(header)]
    for r in rows:
        lines.append(",".join(str(x) if x is not None else "N/A" for x in r))
    if avg_row:
        lines.append(",".join(str(x) if x is not None else "N/A" for x in avg_row))
    return "\n".join(lines)


def generate_report(model="trades_l2", dataset="visa", eps_l2=None, out_path=None):
    # Resolve model tag for searching logs
    if "trades_l2" in model or model == "trades-l2":
        eps_val = float(eps_l2) if eps_l2 is not None else TRADES_EPS_L2
        search_tag = f"trades_l2_eps{eps_val:.1f}"
        method_title = f"ADVERSARIAL MODEL (TRADES L2 EPS{eps_val:.1f})"
        summary_title = f"TRADES L2 (EPS{eps_val:.1f}) ADV MODEL"
    elif model in ["trades", "trades_linf"]:
        search_tag = "adv_model"
        method_title = "ADVERSARIAL MODEL (TRADES)"
        summary_title = "TRADES ADV MODEL"
    elif model == "ramp":
        search_tag = "ramp"
        method_title = "ADVERSARIAL MODEL (RAMP)"
        summary_title = "RAMP ADV MODEL"
    else:
        search_tag = model
        method_title = f"ADVERSARIAL MODEL ({model.upper()})"
        summary_title = f"{model.upper()} ADV MODEL"

    clean_data, attack_data = collect_results_for_model(search_tag, dataset)

    # Collect clean baseline model data from logs (not hardcoded)
    clean_baseline_clean, clean_baseline_attacks = collect_results_for_model("clean_model", dataset)
    # Also search original clean baseline runs (slurm_pg_trades_pg_*.out) for PGD Linf if missing
    clean_pg_clean, clean_pg_attacks = collect_results_for_model("pg_trades_pg", dataset)
    for cls in CLASSES:
        if cls in clean_pg_clean and cls not in clean_baseline_clean:
            clean_baseline_clean[cls] = clean_pg_clean[cls]
        if cls in clean_pg_attacks:
            for atk_k, atk_v in clean_pg_attacks[cls].items():
                if cls not in clean_baseline_attacks or atk_k not in clean_baseline_attacks[cls]:
                    clean_baseline_attacks[cls][atk_k] = atk_v

    # 1. Clean Table
    clean_header = ["Class", "Clean Image AUC", "Clean Pixel AUC"]
    for img_col, pix_col in ATTACK_COLUMNS:
        clean_header.extend([img_col, pix_col])

    clean_rows = []
    clean_sums = defaultdict(float)
    clean_counts = defaultdict(int)

    for cls in CLASSES:
        c_pair = clean_baseline_clean.get(cls)
        c_img = c_pair[0] if c_pair else None
        c_pix = c_pair[1] if c_pair else None
        row = [cls, f"{c_img:.4f}" if c_img is not None else "N/A", f"{c_pix:.4f}" if c_pix is not None else "N/A"]
        if c_img is not None:
            clean_sums["clean_img"] += c_img
            clean_sums["clean_pix"] += c_pix
            clean_counts["clean"] += 1

        cls_attacks = clean_baseline_attacks.get(cls, {})
        for atk in ATTACK_KEYS:
            pair = cls_attacks.get(atk)
            if pair is not None:
                a_img, a_pix = pair
                row.extend([f"{a_img:.4f}", f"{a_pix:.4f}"])
                clean_sums[f"{atk}_img"] += a_img
                clean_sums[f"{atk}_pix"] += a_pix
                clean_counts[atk] += 1
            else:
                row.extend(["N/A", "N/A"])
        clean_rows.append(row)

    clean_avg = ["Average"]
    if clean_counts["clean"] > 0:
        clean_avg.extend([f"{clean_sums['clean_img'] / clean_counts['clean']:.4f}", f"{clean_sums['clean_pix'] / clean_counts['clean']:.4f}"])
    else:
        clean_avg.extend(["N/A", "N/A"])

    for atk in ATTACK_KEYS:
        if clean_counts[atk] > 0:
            clean_avg.extend([f"{clean_sums[f'{atk}_img'] / clean_counts[atk]:.4f}", f"{clean_sums[f'{atk}_pix'] / clean_counts[atk]:.4f}"])
        else:
            clean_avg.extend(["N/A", "N/A"])

    # 2. Adversarial Table
    adv_header = list(clean_header)
    adv_rows = []
    adv_sums = defaultdict(float)
    adv_counts = defaultdict(int)

    for cls in CLASSES:
        c_img, c_pix = clean_data.get(cls, (None, None))
        row = [cls, f"{c_img:.4f}" if c_img is not None else "N/A", f"{c_pix:.4f}" if c_pix is not None else "N/A"]
        if c_img is not None:
            adv_sums["clean_img"] += c_img
            adv_sums["clean_pix"] += c_pix
            adv_counts["clean"] += 1

        for atk in ATTACK_KEYS:
            pair = attack_data.get(cls, {}).get(atk)
            if pair is not None:
                a_img, a_pix = pair
                row.extend([f"{a_img:.4f}", f"{a_pix:.4f}"])
                adv_sums[f"{atk}_img"] += a_img
                adv_sums[f"{atk}_pix"] += a_pix
                adv_counts[atk] += 1
            else:
                row.extend(["N/A", "N/A"])
        adv_rows.append(row)

    adv_avg = ["Average"]
    if adv_counts["clean"] > 0:
        adv_avg.extend([f"{adv_sums['clean_img'] / adv_counts['clean']:.4f}", f"{adv_sums['clean_pix'] / adv_counts['clean']:.4f}"])
    else:
        adv_avg.extend(["N/A", "N/A"])

    for atk in ATTACK_KEYS:
        if adv_counts[atk] > 0:
            adv_avg.extend([f"{adv_sums[f'{atk}_img'] / adv_counts[atk]:.4f}", f"{adv_sums[f'{atk}_pix'] / adv_counts[atk]:.4f}"])
        else:
            adv_avg.extend(["N/A", "N/A"])

    # 3. Comparison Summary Table
    comp_header = ["Metric", "Clean Model Image AUC", "Clean Model Pixel AUC",
                   f"{summary_title} Image AUC", f"{summary_title} Pixel AUC",
                   "Delta Image AUC", "Delta Pixel AUC"]
    comp_rows = []

    for display_name, key in METRIC_DISPLAY_NAMES:
        if key == "clean":
            c_i = float(clean_avg[1]) if clean_avg[1] != "N/A" else None
            c_p = float(clean_avg[2]) if clean_avg[2] != "N/A" else None
            m_i = float(adv_avg[1]) if adv_avg[1] != "N/A" else None
            m_p = float(adv_avg[2]) if adv_avg[2] != "N/A" else None
        else:
            idx = ATTACK_KEYS.index(key)
            c_i = float(clean_avg[3 + 2 * idx]) if clean_avg[3 + 2 * idx] != "N/A" else None
            c_p = float(clean_avg[4 + 2 * idx]) if clean_avg[4 + 2 * idx] != "N/A" else None
            m_i = float(adv_avg[3 + 2 * idx]) if adv_avg[3 + 2 * idx] != "N/A" else None
            m_p = float(adv_avg[4 + 2 * idx]) if adv_avg[4 + 2 * idx] != "N/A" else None

        c_i_str = f"{c_i:.4f}" if c_i is not None else "N/A"
        c_p_str = f"{c_p:.4f}" if c_p is not None else "N/A"
        m_i_str = f"{m_i:.4f}" if m_i is not None else "N/A"
        m_p_str = f"{m_p:.4f}" if m_p is not None else "N/A"

        if c_i is not None and m_i is not None:
            d_i = m_i - c_i
            d_i_str = f"{d_i:+.4f}"
        else:
            d_i_str = "N/A"

        if c_p is not None and m_p is not None:
            d_p = m_p - c_p
            d_p_str = f"{d_p:+.4f}"
        else:
            d_p_str = "N/A"

        comp_rows.append([display_name, c_i_str, c_p_str, m_i_str, m_p_str, d_i_str, d_p_str])

    # Build entire CSV document
    output_parts = [
        f"=== CLEAN MODEL EVALUATION RESULTS ({dataset.upper()}) ===",
        format_table(clean_header, clean_rows, clean_avg),
        "",
        "",
        f"=== {method_title} EVALUATION RESULTS ({dataset.upper()}) ===",
        format_table(adv_header, adv_rows, adv_avg),
        "",
        "",
        f"=== COMPARISON SUMMARY ({summary_title} vs CLEAN MODEL) ===",
        format_table(comp_header, comp_rows)
    ]

    csv_content = "\n".join(output_parts) + "\n"

    if out_path:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        with open(out_path, "w") as f:
            f.write(csv_content)
        print(f"Results saved successfully to: {out_path}")
    else:
        print(csv_content)

    return csv_content


def main():
    parser = argparse.ArgumentParser(description="Generate 3-table Evaluation Summary CSV")
    parser.add_argument("--model", type=str, default="trades_l2",
                        help="Target model evaluated: 'trades_l2', 'trades', or 'ramp' (default: 'trades_l2').")
    parser.add_argument("--eps_l2", "--eps", type=float, default=None, dest="eps_l2",
                        help="L2 epsilon for disambiguation (e.g. 1.5, 3.0, 5.0).")
    parser.add_argument("--dataset", type=str, default=DATASET,
                        help="Dataset evaluated: 'visa' or 'mvtec' (default: from config).")
    parser.add_argument("--out", type=str, default=None,
                        help="Output CSV filepath (default: results/results_<dataset>_<model>.csv).")
    args = parser.parse_args()

    if "trades_l2" in args.model or args.model == "trades-l2":
        eps_val = float(args.eps_l2) if args.eps_l2 is not None else TRADES_EPS_L2
        default_out = os.path.join(RESULTS_DIR, f"results_{args.dataset}_trades_l2_eps{eps_val:.1f}.csv")
    else:
        default_out = os.path.join(RESULTS_DIR, f"results_{args.dataset}_{args.model}.csv")

    out_path = args.out or default_out
    generate_report(args.model, args.dataset, args.eps_l2, out_path)


if __name__ == "__main__":
    main()
