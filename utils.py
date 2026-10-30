"""
Shared CLI & Runtime Utilities
==============================
Eliminates duplicated patterns across CLI runners.
"""

import os
import gc
import sys
import json
import logging
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch

from configs.default_config import VISA_CLASSES, MVTEC_CLASSES


def setup_logger(name: str = "eval", log_file: Optional[str] = None) -> logging.Logger:
    """Configures dual logging to console and optional persistent log file."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers = []
    formatter = logging.Formatter(fmt="[%(asctime)s] [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    if log_file:
        os.makedirs(os.path.dirname(os.path.abspath(log_file)), exist_ok=True)
        file_handler = logging.FileHandler(log_file, mode="a", encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def resolve_target_classes(config: dict, cli_classes: Optional[List[str]] = None) -> List[str]:
    """Resolves the list of target classes from CLI args and config."""
    if cli_classes:
        return cli_classes
    dataset = config.get("dataset", "visa").lower()
    class_name = str(config.get("class_name", "")).lower()
    if class_name == "all":
        return VISA_CLASSES if dataset == "visa" else MVTEC_CLASSES
    return [config.get("class_name", "candle")]


def cleanup_gpu():
    """Frees GPU memory with garbage collection and cache clearing."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def print_banner(title: str, details: dict = None, width: int = 75):
    """Prints a formatted section banner with optional key-value details."""
    print("\n" + "=" * width)
    print(title)
    if details:
        for k, v in details.items():
            print(f"{k}: {v}")
    print("=" * width + "\n")


def print_class_header(idx: int, total: int, class_name: str, width: int = 75):
    """Prints a class iteration header."""
    print("\n" + "#" * width)
    print(f"[{idx}/{total}]: {class_name.upper()}")
    print("#" * width)


SUMMARY_KEYS = ("image_auroc", "pixel_auroc")


def aggregate_eval_results(out_dir) -> Optional[dict]:
    """
    Class-mean summary over ALL per-class result files in results/<tag>/.
    Per-class SLURM jobs share one directory, so the summary must not be built from the
    classes of a single invocation (that overwrote summary.json with one class).
    """
    out_dir = Path(out_dir)
    rows = {}
    for f in sorted(out_dir.glob("*.json")):
        if f.name == "summary.json":
            continue
        try:
            r = json.loads(f.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if "clean" in r and "headline" in r:
            rows[r.get("class", f.stem)] = r
    if not rows:
        return None

    def _mean(vals):
        vals = [v for v in vals if v is not None]
        return round(float(np.mean(vals)), 2) if vals else None

    summary = {
        "n_classes": len(rows),
        "classes": sorted(rows),
        "clean": {k: _mean([r["clean"].get(k) for r in rows.values()]) for k in SUMMARY_KEYS},
        "robust": {k: _mean([r["headline"].get(k) for r in rows.values()]) for k in SUMMARY_KEYS
                   if any(k in r["headline"] for r in rows.values())},
        "per_class": {c: {"clean": {k: r["clean"].get(k) for k in SUMMARY_KEYS},
                          "robust": {k: r["headline"].get(k) for k in SUMMARY_KEYS if k in r["headline"]},
                          "flags": len(r.get("flags", []))}
                      for c, r in sorted(rows.items())},
    }
    configs = {json.dumps(r.get("eval_config"), sort_keys=True) for r in rows.values()}
    if len(configs) == 1:
        summary["eval_config"] = next(iter(rows.values())).get("eval_config")
    else:
        summary["warning"] = "per-class files were produced with different eval configs; means mix protocols"
    return summary


def write_eval_summary(out_dir) -> Optional[dict]:
    """Recomputes and writes results/<tag>/summary.json from every per-class file present."""
    summary = aggregate_eval_results(out_dir)
    if summary is not None:
        (Path(out_dir) / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary
