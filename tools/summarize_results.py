#!/usr/bin/env python3
"""
Aggregate results/<tag>/<class>.json into one table (markdown to stdout).
    python tools/summarize_results.py p1_v0_noreg_strong100 p1_patchguard_strong100
    python tools/summarize_results.py --write dino_trades_pg1000   # also rewrite results/<tag>/summary.json
Columns: clean image/pixel AUROC, robust image AUROC (detection attack, worst case over
attacks), robust pixel AUROC (flip attack), and any sanity flags.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
ROOT = PROJECT_ROOT / "results"


def load(tag):
    rows = {}
    for f in sorted((ROOT / tag).glob("*.json")):
        if f.name == "summary.json":
            continue
        r = json.loads(f.read_text())
        rows[r["class"]] = r
    return rows


def main(tags, write=False):
    for tag in tags:
        rows = load(tag)
        if not rows:
            print(f"## {tag}: no results\n")
            continue
        print(f"## {tag}\n")
        print("| class | clean img | clean pix | robust img (det) | robust pix (flip) | flags |")
        print("|---|---|---|---|---|---|")
        acc = {k: [] for k in ("ci", "cp", "ri", "rp")}
        for cls, r in rows.items():
            ci, cp = r["clean"]["image_auroc"], r["clean"]["pixel_auroc"]
            ri, rp = r["headline"].get("image_auroc", np.nan), r["headline"].get("pixel_auroc", np.nan)
            for k, v in zip(acc, (ci, cp, ri, rp)):
                acc[k].append(v)
            print(f"| {cls} | {ci:.1f} | {cp:.1f} | {ri:.1f} | {rp:.1f} | {len(r.get('flags', []))} |")
        m = {k: np.nanmean(v) for k, v in acc.items()}
        print(f"| **mean ({len(rows)})** | {m['ci']:.1f} | {m['cp']:.1f} | {m['ri']:.1f} | {m['rp']:.1f} | |\n")
        if write:
            from utils import write_eval_summary
            s = write_eval_summary(ROOT / tag)
            print(f"wrote {ROOT / tag / 'summary.json'} ({s['n_classes']} classes)"
                  + (f"  WARNING: {s['warning']}" if "warning" in s else "") + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tags", nargs="+")
    ap.add_argument("--write", action="store_true", help="rewrite results/<tag>/summary.json from all per-class files")
    a = ap.parse_args()
    main(a.tags, write=a.write)
