"""
Shared CLI & Runtime Utilities
==============================
Eliminates duplicated patterns across CLI runners.
"""

import gc
import torch
from typing import List, Optional

from configs.default_config import VISA_CLASSES, MVTEC_CLASSES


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
