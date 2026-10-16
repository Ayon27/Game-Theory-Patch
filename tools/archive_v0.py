#!/usr/bin/env python3
"""
Phase 0: archive finished pre-fix DINO checkpoints as the "v0_noreg" ablation run.

The pre-fix code never applied the attention regularizer, so these checkpoints are
TRADES-without-attention-reg (alpha = 0). A class is archived only when its training
output contains "Training completed" AND the checkpoint was written before that log's
last modification (i.e. the run is finished and the file is final). Safe to re-run.

Usage:
    python tools/archive_v0.py --logs logs/*.log /path/to/ondemand/*/*.out
"""
import argparse
import glob
import hashlib
import json
import os
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from configs.default_config import VISA_CLASSES  # noqa: E402


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def finished_classes(log_files):
    done = {}
    for lf in log_files:
        try:
            text = open(lf, errors="ignore").read()
        except OSError:
            continue
        classes = re.findall(r"STARTING ADVERSARIAL TRAINING: DINO ON VISA \((\w+)\)", text)
        # Only single-class logs: multi-class batch logs cannot be attributed reliably.
        if len(classes) != 1 or "Training completed" not in text:
            continue
        mtime = os.path.getmtime(lf)
        if classes[0] not in done or mtime > done[classes[0]][1]:
            done[classes[0]] = (lf, mtime)
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", nargs="+", required=True)
    ap.add_argument("--src", default=str(ROOT / "checkpoints" / "dino"))
    ap.add_argument("--dst", default=str(ROOT / "checkpoints" / "runs" / "v0_noreg"))
    args = ap.parse_args()

    logs = [p for pat in args.logs for p in glob.glob(pat)]
    done = finished_classes(logs)
    for cls in VISA_CLASSES:
        out_dir = Path(args.dst) / f"visa_{cls}"
        if (out_dir / "DONE").exists():
            print(f"[skip] {cls}: already archived")
            continue
        if cls not in done:
            print(f"[wait] {cls}: no completed training log yet")
            continue
        src = Path(args.src) / f"visa_{cls}_last.pth"
        log_file, log_mtime = done[cls]
        if not src.exists() or src.stat().st_mtime > log_mtime + 60:
            print(f"[wait] {cls}: checkpoint newer than completed log (another run in progress?)")
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, out_dir / "last.pth")
        meta = {
            "run": "v0_noreg",
            "note": "pre-fix TRADES; attention regularizer inactive (bug), i.e. alpha=0 ablation",
            "source": str(src),
            "training_log": log_file,
            "sha256": sha256(out_dir / "last.pth"),
            "code_commit": "0e9c8b7",
        }
        (out_dir / "config.json").write_text(json.dumps(meta, indent=2))
        (out_dir / "DONE").write_text("archived\n")
        print(f"[ok]   {cls}: archived from {log_file}")


if __name__ == "__main__":
    main()
