"""
Shared CLI & Runtime Utilities
==============================
Eliminates duplicated patterns across CLI runners.
"""

import os
import gc
import sys
import logging
import torch
from typing import List, Optional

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
