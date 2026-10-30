#!/usr/bin/env python3
"""
Adversarial Robustness Evaluation (threat-aligned)
==================================================
Image AUROC is reported under the DETECTION attack (on the reported score, mean top-k
patch logits). Pixel AUROC is reported under PatchGuard's FLIP (localization) attack.
Optionally the image head is evaluated under the HEAD attack.

Protocols
  pg     : PatchGuard's PGD settings -- no random start, alpha = 2.5*eps/T, last iterate.
           Not identical to PatchGuard's reported numbers: they score image AUROC under their
           patch (flip-style) attack, here it is scored under the detection attack; their code
           smooths with sigma=6/radius=7 and top_k=3 (paper: k=5), defaults here are 4/5 and 5.
  strong : random start, alpha = --attack_step_size (default 2/255), --restarts R, per-sample best iterate.

Attacks: pgd, apgd, square (black-box). A per-sample worst case across all requested
attacks is also reported ("worst").

Checkpoint sources (exactly one):
  --run_name NAME [--which last|ema]  -> checkpoints/runs/NAME/<dataset>_<cls>/<which>.pth (requires DONE)
  --baseline patchguard               -> checkpoints/baselines/patchguard/patchguard_<dataset>_<cls>.pth
  --checkpoint_template PATH          -> explicit path with '{cls}' and '{dataset}' placeholders
  (legacy) --model_name M --checkpoint_type last -> checkpoints/M/<dataset>_<cls>_last.pth,
                                         refused if modified < 15 min ago (may still be training)

Examples
  python run_eval_adv.py --run_name v0_noreg --classes capsules fryum --protocol strong --steps 100 --restarts 2
  python run_eval_adv.py --baseline patchguard --class_name all --protocol pg --steps 1000
  python run_eval_adv.py --run_name dev_R2 --class_name all --attacks pgd apgd square --square_classes capsules
"""

import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Dict, List

import torch
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.default_config import add_common_cli_arguments, parse_and_merge_config, DEFAULT_CONFIG  # noqa: E402
from datasets.utils import get_dataloader, patchify, label_patch, get_auc  # noqa: E402
from models.model_wrapper import get_model  # noqa: E402
from models.model_utils import PATCHGUARD_KEY_MAP, PATCHGUARD_ALLOW_MISSING  # noqa: E402
from attacks.attack_suite import (  # noqa: E402
    attack_objective, generate_pgd_adversarial, generate_apgd_adversarial, generate_square_adversarial,
)
from utils import resolve_target_classes, cleanup_gpu, setup_logger, write_eval_summary  # noqa: E402

# Which metric each objective's attack is reported for.
OBJECTIVE_METRIC = {"detection": "image_auroc", "flip": "pixel_auroc", "head": "head_auroc"}


def file_fingerprint(path: str) -> Dict[str, str]:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return {"path": path, "sha256": h.hexdigest()[:16],
            "mtime": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(os.path.getmtime(path)))}


def resolve_checkpoint(args, dataset: str, cls: str, logger) -> Dict:
    root = Path(args.checkpoint_dir)
    if args.run_name:
        run_dir = root / "runs" / args.run_name / f"{dataset}_{cls}"
        if not (run_dir / "DONE").exists():
            raise FileNotFoundError(f"{run_dir} has no DONE marker (training unfinished or missing)")
        ckpt = run_dir / f"{args.which}.pth"
        run_cfg = json.loads((run_dir / "config.json").read_text()) if (run_dir / "config.json").exists() else {}
        return {"path": str(ckpt), "kind": "ours", "run_config": run_cfg}
    if args.baseline == "patchguard":
        ckpt = root / "baselines" / "patchguard" / f"patchguard_{dataset}_{cls}.pth"
        return {"path": str(ckpt), "kind": "patchguard"}
    if args.checkpoint_template:
        return {"path": args.checkpoint_template.format(cls=cls, dataset=dataset), "kind": "ours"}
    ckpt = root / args.model_name / f"{dataset}_{cls}_{args.checkpoint_type}.pth"
    if ckpt.exists() and (time.time() - ckpt.stat().st_mtime) < 15 * 60 and not args.allow_fresh:
        raise RuntimeError(f"{ckpt} was modified < 15 min ago; it may still be training (use --allow_fresh)")
    logger.warning(f"  Legacy checkpoint path {ckpt}: prefer --run_name with a DONE marker.")
    return {"path": str(ckpt), "kind": "ours"}


def build_model(args, config, ckpt: Dict, device: str):
    is_pg = ckpt["kind"] == "patchguard"
    # The backbone architecture must match training; take it from the run's config.json.
    hf_path = ckpt.get("run_config", {}).get("dino_hf_path") or config["dino_hf_path"]
    if is_pg:
        hf_path = DEFAULT_CONFIG["dino_hf_path"]  # PatchGuard's released weights
    model = get_model(
        model_name="dino" if is_pg else args.model_name,
        training_type=config.get("training_type", DEFAULT_CONFIG["training_type"]),
        mode="both", num_classes=2, image_size=config["image_size"], device=device,
        checkpoint_path=ckpt["path"],
        pretrained=False if (is_pg or args.model_name == "dino") else config.get("pretrained", True),
        strict=True,
        key_map=PATCHGUARD_KEY_MAP if is_pg else None,
        allow_missing=PATCHGUARD_ALLOW_MISSING if is_pg else (),
        dino_hf_path=hf_path,
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def run_attack(model, name: str, x, y, pm, objective: str, args):
    eps = args.epsilon
    if name == "pgd":
        if args.protocol == "pg":
            return generate_pgd_adversarial(model, x, y, pm, epsilon=eps, steps=args.steps,
                                            step_size=2.5 * eps / args.steps, mode="both",
                                            random_start=False, objective=objective,
                                            restarts=1, track_best=False, top_k=args.top_k_patch)
        return generate_pgd_adversarial(model, x, y, pm, epsilon=eps, steps=args.steps,
                                        step_size=args.attack_step_size, mode="both",
                                        random_start=True, objective=objective, restarts=args.restarts,
                                        track_best=True, top_k=args.top_k_patch)
    if name == "apgd":
        return generate_apgd_adversarial(model, x, y, pm, epsilon=eps, n_iter=args.apgd_iters,
                                         n_restarts=args.restarts, mode="both", objective=objective,
                                         top_k=args.top_k_patch)
    if name == "square":
        return generate_square_adversarial(model, x, y, pm, epsilon=eps, n_queries=args.square_queries,
                                           mode="both", objective=objective, top_k=args.top_k_patch)
    raise ValueError(name)


def metrics_from(scores: List[torch.Tensor], logits: List[torch.Tensor], labels, masks, args) -> Dict[str, float]:
    img, pix = get_auc(scores, labels, masks, patches_per_side=16, sigma=args.sigma,
                       radius=args.radius, top_k=args.top_k_patch)
    out = {"image_auroc": round(img * 100, 2), "pixel_auroc": round(pix * 100, 2)}
    if logits and logits[0] is not None:
        z = torch.cat(logits)
        yy = torch.cat(labels).view(-1).numpy()
        out["head_auroc"] = round(float(roc_auc_score(yy, (z[:, 1] - z[:, 0]).numpy())) * 100, 2)
    return out


def evaluate_class(model, loader, args, has_head: bool, attacks: List[str], device: str, logger) -> Dict:
    objectives = [o for o in args.objectives if o != "head" or has_head]
    labels_all, masks_all = [], []
    clean = {"s": [], "z": []}
    # adv[(attack, objective)] and worst[objective] hold per-batch scores/logits
    adv = {(a, o): {"s": [], "z": [], "obj": []} for a in attacks for o in objectives}
    worst = {o: {"s": [], "z": []} for o in objectives}
    flags = []

    for bi, batch in enumerate(loader):
        x, y, m = batch[0].to(device), batch[1].to(device), batch[2].to(device)
        pm = label_patch(patchify(m.unsqueeze(1), patch_size=args.patch_size)).to(device)
        with torch.no_grad():
            z, s = model(x)
        clean["s"].append(s.float().cpu()); clean["z"].append(z.float().cpu() if has_head else None)
        labels_all.append(y.cpu()); masks_all.append(m.cpu())

        for o in objectives:
            best_obj = None
            best_s, best_z = None, None
            for a in attacks:
                xa = run_attack(model, a, x, y, pm, o, args)
                linf = (xa - x).abs().max().item()
                if linf > args.epsilon + 1e-5:
                    flags.append(f"{a}/{o}: |delta|_inf={linf * 255:.3f}/255 exceeds eps")
                with torch.no_grad():
                    za, sa = model(xa)
                    ov = attack_objective((za, sa), y, pm, o, "both", args.top_k_patch)
                rec = adv[(a, o)]
                rec["s"].append(sa.float().cpu()); rec["z"].append(za.float().cpu() if has_head else None)
                rec["obj"].append(ov.cpu())
                if best_obj is None:
                    best_obj, best_s, best_z = ov.clone(), sa.clone(), za.clone()
                else:
                    better = ov > best_obj
                    best_obj = torch.where(better, ov, best_obj)
                    best_s[better], best_z[better] = sa[better], za[better]
            worst[o]["s"].append(best_s.float().cpu())
            worst[o]["z"].append(best_z.float().cpu() if has_head else None)
        if args.max_batches and bi + 1 >= args.max_batches:
            break

    res = {"clean": metrics_from(clean["s"], clean["z"] if has_head else [], labels_all, masks_all, args),
           "attacks": {}, "headline": {}, "flags": flags}
    for (a, o), rec in adv.items():
        mt = metrics_from(rec["s"], rec["z"] if has_head else [], labels_all, masks_all, args)
        mt["mean_objective"] = round(float(torch.cat(rec["obj"]).mean()), 4)
        res["attacks"][f"{a}/{o}"] = mt
    for o, rec in worst.items():
        mt = metrics_from(rec["s"], rec["z"] if has_head else [], labels_all, masks_all, args)
        res["attacks"][f"worst/{o}"] = mt
        key = OBJECTIVE_METRIC[o]
        res["headline"][key] = mt[key]
    for key, val in res["headline"].items():
        if val > res["clean"].get(key, 100.0) + 0.5:
            res["flags"].append(f"{key}: adversarial {val} > clean {res['clean'][key]} (attack failure?)")
    return res


def monotonic_check(model, loader, args, device: str) -> Dict:
    """On the first `--check_images` test images: the detection objective must not decrease
    when the PGD budget grows from T1 to T2 steps (same protocol)."""
    xs, ys, ms = [], [], []
    for batch in loader:
        xs.append(batch[0]); ys.append(batch[1]); ms.append(batch[2])
        if sum(len(t) for t in xs) >= args.check_images:
            break
    x = torch.cat(xs)[:args.check_images].to(device)
    y = torch.cat(ys)[:args.check_images].to(device)
    m = torch.cat(ms)[:args.check_images].to(device)
    pm = label_patch(patchify(m.unsqueeze(1), patch_size=args.patch_size)).to(device)
    out = {}
    for T in args.check_steps:
        vals = []
        for i in range(0, len(x), args.test_batch_size):
            sl = slice(i, i + args.test_batch_size)
            xa = generate_pgd_adversarial(model, x[sl], y[sl], pm[sl], epsilon=args.epsilon, steps=T,
                                          step_size=2.5 * args.epsilon / T, mode="both", random_start=False,
                                          objective="detection", top_k=args.top_k_patch)
            with torch.no_grad():
                vals.append(attack_objective(model(xa), y[sl], pm[sl], "detection", "both", args.top_k_patch).cpu())
        out[str(T)] = round(float(torch.cat(vals).mean()), 4)
    t = [out[str(T)] for T in args.check_steps]
    out["ok"] = all(b >= a - 1e-3 for a, b in zip(t, t[1:]))
    return out


def main():
    ap = argparse.ArgumentParser(description="Threat-aligned adversarial evaluation (detection + flip attacks)")
    ap = add_common_cli_arguments(ap)
    src = ap.add_argument_group("checkpoint source")
    src.add_argument("--which", type=str, default="last", choices=["last", "ema"])
    src.add_argument("--baseline", type=str, default=None, choices=["patchguard"])
    src.add_argument("--checkpoint_template", type=str, default=None)
    src.add_argument("--checkpoint_type", type=str, default="last", choices=["wa", "last"])
    src.add_argument("--allow_fresh", action="store_true")
    atk = ap.add_argument_group("attack")
    atk.add_argument("--protocol", type=str, default="strong", choices=["pg", "strong"])
    atk.add_argument("--attacks", nargs="+", default=["pgd"], choices=["pgd", "apgd", "square"])
    atk.add_argument("--objectives", nargs="+", default=["detection", "flip"], choices=["detection", "flip", "head"])
    atk.add_argument("--epsilon", type=float, default=8.0 / 255.0)
    atk.add_argument("--steps", type=int, default=100)
    atk.add_argument("--attack_step_size", type=float, default=2.0 / 255.0, help="strong protocol step size")
    atk.add_argument("--restarts", type=int, default=1)
    atk.add_argument("--apgd_iters", type=int, default=100)
    atk.add_argument("--square_queries", type=int, default=5000)
    atk.add_argument("--square_classes", nargs="*", default=None,
                     help="Run Square only on these classes (it is expensive). Default: all.")
    met = ap.add_argument_group("metrics & checks")
    met.add_argument("--sigma", type=int, default=4)
    met.add_argument("--radius", type=int, default=5)
    met.add_argument("--max_batches", type=int, default=0, help="debug: limit test batches per class")
    met.add_argument("--monotonic_check", action="store_true")
    met.add_argument("--check_images", type=int, default=64)
    met.add_argument("--check_steps", nargs="+", type=int, default=[10, 100])
    met.add_argument("--tag", type=str, default=None, help="results/<tag>/ output directory name")
    met.add_argument("--log_file", type=str, default=None)
    args = ap.parse_args()
    config = parse_and_merge_config(args)
    args.model_name = config["model_name"]

    if sum(bool(v) for v in (args.run_name, args.baseline, args.checkpoint_template)) > 1:
        ap.error("Use only one of --run_name / --baseline / --checkpoint_template")

    device = config["device"]
    dataset = config["dataset"].lower()
    src_name = args.run_name or args.baseline or ("template" if args.checkpoint_template else f"legacy_{args.model_name}")
    tag = args.tag or f"{src_name}_{args.which if args.run_name else ''}_{args.protocol}{args.steps}_{'-'.join(args.attacks)}".replace("__", "_")
    out_dir = PROJECT_ROOT / "results" / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger("adv_eval", log_file=args.log_file or str(out_dir / "eval.log"))
    classes = resolve_target_classes(config, args.classes)

    eval_cfg = {k: getattr(args, k) for k in ("protocol", "attacks", "objectives", "steps", "attack_step_size",
                                               "restarts", "apgd_iters", "square_queries", "sigma", "radius",
                                               "top_k_patch", "max_batches")}
    eval_cfg["epsilon_255"] = round(args.epsilon * 255, 3)
    logger.info("=" * 90)
    logger.info(f"THREAT-ALIGNED ADVERSARIAL EVALUATION | source={src_name} | dataset={dataset} | out={out_dir}")
    logger.info(f"config={json.dumps(eval_cfg)}")
    logger.info("=" * 90)

    summary = {}
    for idx, cls in enumerate(classes, 1):
        logger.info(f"[{idx}/{len(classes)}] {cls}")
        try:
            ckpt = resolve_checkpoint(args, dataset, cls, logger)
            fp = file_fingerprint(ckpt["path"])
            logger.info(f"  checkpoint {fp}")
            _, loader = get_dataloader(dataset, cls, data_dir=config["data_dir"], image_size=config["image_size"],
                                       train_batch_size=args.test_batch_size, test_batch_size=args.test_batch_size,
                                       num_workers=config["num_workers"], seed=config["seed"],
                                       max_samples=config["samples"])
            model = build_model(args, config, ckpt, device)
            attacks = [a for a in args.attacks
                       if a != "square" or args.square_classes is None or cls in args.square_classes]
            t0 = time.time()
            torch.manual_seed(config["seed"])
            res = evaluate_class(model, loader, args, ckpt["kind"] == "ours", attacks, device, logger)
            if args.monotonic_check:
                res["monotonic_check"] = monotonic_check(model, loader, args, device)
                if not res["monotonic_check"]["ok"]:
                    res["flags"].append(f"objective not monotone in steps: {res['monotonic_check']}")
            res.update({"class": cls, "checkpoint": fp, "eval_config": eval_cfg, "seconds": round(time.time() - t0, 1)})
            (out_dir / f"{cls}.json").write_text(json.dumps(res, indent=2))
            summary[cls] = res
            h = res["headline"]
            logger.info(f"  clean img/pix {res['clean']['image_auroc']:6.2f}/{res['clean']['pixel_auroc']:6.2f} | "
                        f"robust img(det) {h.get('image_auroc', float('nan')):6.2f} pix(flip) {h.get('pixel_auroc', float('nan')):6.2f}"
                        + (f" head {h['head_auroc']:6.2f}" if "head_auroc" in h else "") + f" ({res['seconds']}s)")
            for f in res["flags"]:
                logger.warning(f"  FLAG: {f}")
            del model
            cleanup_gpu()
        except Exception as e:
            logger.error(f"  {cls}: {e}")
            logger.error(traceback.format_exc())

    if summary:
        # Aggregate every per-class file in out_dir, not just this invocation's classes.
        mean = write_eval_summary(out_dir)
        logger.info(f"MEAN over {mean['n_classes']} classes in {out_dir.name}: clean {mean['clean']} | "
                    f"robust {mean['robust']}" + (f" | WARNING: {mean['warning']}" if "warning" in mean else ""))


if __name__ == "__main__":
    main()
