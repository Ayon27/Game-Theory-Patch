#!/usr/bin/env python3
"""
Aggregate results/<tag>/<class>.json into one table (markdown to stdout).

    python tools/summarize_results.py p1_v0_noreg_strong100 p1_patchguard_strong100
Columns: clean image/pixel AUROC, robust image AUROC (detection attack, worst case over
attacks), robust pixel AUROC (flip attack), and any sanity flags.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent / "results"


def load(tag):
    rows = {}
    for f in sorted((ROOT / tag).glob("*.json")):
        if f.name == "summary.json":
            continue
        r = json.loads(f.read_text())
        rows[r["class"]] = r
    return rows


def main(tags):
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


if __name__ == "__main__":
    main(sys.argv[1:])
