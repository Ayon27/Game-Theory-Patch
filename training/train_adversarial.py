"""
Adversarial Training Engine for VisA and MVTec
==============================================
training_mode:
  trades     : multi-task TRADES (training/losses.trades_loss) -- our method
  patchguard : PatchGuard recipe (adversarial BCE + attention reg) -- baseline B2/B3
  pgd_at     : plain PGD-AT with the clean supervised loss

Outputs (nothing is overwritten mid-evaluation):
  checkpoints/runs/<run_name>/<dataset>_<class>/{last.pth, ema.pth, config.json, metrics.jsonl, DONE}
"""

import copy
import json
import math
import os
import time

import torch
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR

from configs.default_config import DEFAULT_CONFIG, set_seed, get_class_beta
from datasets.utils import get_dataloader, patchify, label_patch
from datasets.pseudo_anomaly import make_anomaly_generator
from datasets.aux_normals import AuxNormalPool
from models.model_wrapper import get_model
from attacks.attack_suite import generate_pgd_adversarial
from training.losses import UnifiedLoss, trades_loss, patchguard_loss, inner_gradient_diagnostics, ramp_loss
from utils import cleanup_gpu


def _backward(loss, scaler, use_scaler):
    if use_scaler:
        scaler.scale(loss).backward()
    else:
        loss.backward()


def _clip_and_step(optimizer, scaler, use_scaler, model, clip_grad):
    if use_scaler:
        if clip_grad > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
        scaler.step(optimizer)
        scaler.update()
    else:
        if clip_grad > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
        optimizer.step()


def get_parameter_groups(model, weight_decay=DEFAULT_CONFIG["weight_decay"]):
    """Weight decay on weights only; none on normalization layers and biases."""
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        n = name.lower()
        (no_decay if ('bn' in n or 'bias' in n or 'norm' in n) else decay).append(param)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


class EMA:
    """Exponential weight averaging (DM-Improves-AT / Gowal et al.): dynamic decay after warmup.
    Buffers (e.g. BN statistics) are copied from the live model."""

    def __init__(self, model: torch.nn.Module, decay: float, warmup_steps: int):
        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.decay, self.warmup = decay, warmup_steps

    @torch.no_grad()
    def update(self, model: torch.nn.Module, step: int):
        if step < self.warmup:
            d = 0.0
        else:
            delta = step - self.warmup
            d = min(self.decay, (1.0 + delta) / (10.0 + delta))
        for pe, pm in zip(self.model.parameters(), model.parameters()):
            pe.mul_(d).add_(pm.detach(), alpha=1.0 - d)
        for be, bm in zip(self.model.buffers(), model.buffers()):
            be.copy_(bm)


def _patch_labels(masks, patch_size, rule):
    return label_patch(patchify(masks, patch_size=patch_size), rule=rule)


def _trades_kwargs(cfg, beta, epsilon_train, step_train, adv_train):
    ss = cfg.get("step_size")
    if ss is None or abs(ss - 2.0 / 255.0) < 1e-6:
        ss = (2.5 * epsilon_train / step_train) if (step_train and step_train > 10) else (2.0 / 255.0)
    return dict(step_size=ss, epsilon=epsilon_train,
                perturb_steps=step_train if adv_train else 0, beta=beta if adv_train else 0.0,
                label_smoothing=cfg["ls"], pos_weight=cfg["pos_weight"], mode=cfg["mode"],
                use_reg=cfg["use_attention_reg"], reg_alpha=cfg["reg_alpha"], reg_type=cfg["reg_type"],
                reg_on_adv=cfg["reg_on_adv"], inner_obj=cfg["inner_obj"], lambda_img=cfg["lambda_img"],
                lambda_patch=cfg["lambda_patch"], lambda_score=cfg["lambda_score"],
                img_clean_weight=cfg["img_clean_weight"], detach_clean_target=cfg["detach_clean_target"],
                inner_train_mode=cfg["inner_train_mode"], top_k=cfg["top_k_patch"], **_detection_kwargs(cfg))


def _detection_kwargs(cfg):
    return dict(rank_weight=cfg["rank_weight"], rank_margin=cfg["rank_margin"], adv_bce_weight=cfg["adv_bce_weight"])


def _ramp_kwargs(cfg, beta):
    return dict(source_norm=cfg["ramp_source_norm"], target_norm=cfg["ramp_target_norm"],
                epsilon_source=cfg["ramp_eps_source"], epsilon_target=cfg["ramp_eps_target"],
                step_train=cfg["step_train"] if cfg["adv_train"] else 0,
                beta=beta if cfg["adv_train"] else 0.0,
                lambda_lp=cfg["ramp_lbd"] if cfg["adv_train"] else 0.0,
                inner_obj=cfg["ramp_inner_obj"],
                attack_method=cfg["ramp_attack"],
                label_smoothing=cfg["ls"], pos_weight=cfg["pos_weight"], mode=cfg["mode"],
                use_reg=cfg["use_attention_reg"], reg_alpha=cfg["reg_alpha"], reg_type=cfg["reg_type"],
                lambda_img=cfg["lambda_img"], lambda_patch=cfg["lambda_patch"], lambda_score=cfg["lambda_score"],
                img_clean_weight=cfg["img_clean_weight"], detach_clean_target=cfg["detach_clean_target"],
                inner_train_mode=cfg["inner_train_mode"], top_k=cfg["top_k_patch"], **_detection_kwargs(cfg))


def train_epoch(model, ema, anomaly_generator, aux_pool, train_loader, optimizer, cfg, beta,
                device, step, scaler, use_amp, amp_dtype):
    """One epoch for training_mode in {'trades', 'patchguard', 'ramp'}: half normal, half pseudo-anomalous loss."""
    model.train()
    use_scaler = scaler is not None and scaler.is_enabled()
    patch_size, mode = cfg["patch_size"], cfg["training_mode"]
    joint = mode in ("trades", "ramp") and cfg["rank_weight"] > 0
    sums, n_seen, skipped = {}, 0, 0
    diag = None

    for bi, batch in enumerate(train_loader):
        if cfg["max_train_batches"] and bi >= cfg["max_train_batches"]:
            break
        clean = batch[0].to(device)
        fg = batch[3]
        if aux_pool is not None:
            clean, fg = aux_pool.mix(clean, fg)
            clean = clean.to(device)
        bs, img_dim = clean.size(0), clean.shape[-1]
        n_patches = (img_dim // patch_size) ** 2

        aug, aug_masks = anomaly_generator(clean.cpu(), fg)
        aug = aug.to(device)
        pm = _patch_labels(aug_masks, patch_size, cfg["patch_label_rule"]).to(device)
        y_norm, y_anom = torch.zeros(bs, dtype=torch.long, device=device), torch.ones(bs, dtype=torch.long, device=device)
        m_norm = torch.zeros(bs, n_patches, device=device)

        if diag is None and mode == "trades" and cfg["adv_train"]:
            diag = inner_gradient_diagnostics(model, aug, y_anom, pm, cfg["epsilon_train"],
                                              cfg["mode"], cfg["top_k_patch"])

        if joint:
            # One batch of B normal + B pseudo-anomalous images: the per-sample attacks are unchanged,
            # the mean losses equal the old 0.5/0.5 branch average, and the ranking loss sees all B*B pairs.
            branches = [(torch.cat([clean, aug]), torch.cat([y_norm, y_anom]), torch.cat([m_norm, pm]))]
        else:
            branches = [(clean, y_norm, m_norm), (aug, y_anom, pm)]
        w_branch = 1.0 / len(branches)

        optimizer.zero_grad(set_to_none=True)
        batch_metrics, ok = [], True
        for x, y, m in branches:
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                if mode == "trades":
                    loss, met = trades_loss(model, x, y, m, **_trades_kwargs(cfg, beta, cfg["epsilon_train"],
                                                                             cfg["step_train"], cfg["adv_train"]))
                elif mode == "ramp":
                    loss, met = ramp_loss(model, x, y, m, **_ramp_kwargs(cfg, beta))
                else:
                    loss, met = patchguard_loss(model, x, m, epsilon=cfg["epsilon_train"], steps=cfg["step_train"],
                                                adv_train=cfg["adv_train"], use_reg=cfg["use_attention_reg"],
                                                reg_type=cfg["reg_type"], reg_alpha=cfg["reg_alpha"])
            if not math.isfinite(met["loss_total"]):
                ok = False
                break
            _backward(w_branch * loss, scaler, use_scaler)
            batch_metrics.append(met)
            del loss
        if not ok:
            optimizer.zero_grad(set_to_none=True)
            skipped += 1
            print("[WARNING] non-finite loss, batch skipped", flush=True)
            continue
        _clip_and_step(optimizer, scaler, use_scaler, model, cfg["clip_grad"])
        step += 1
        if ema is not None:
            ema.update(model, step)

        for tag, met in zip(("joint",) if joint else ("norm", "anom"), batch_metrics):
            for k, v in met.items():
                sums[f"{k}"] = sums.get(k, 0.0) + w_branch * v * bs
                if not joint:
                    sums[f"{tag}/{k}"] = sums.get(f"{tag}/{k}", 0.0) + v * bs
        n_seen += bs

    out = {k: v / max(n_seen, 1) for k, v in sums.items()}
    out["skipped_batches"] = skipped
    if diag:
        out.update(diag)
    return out, step


def train_epoch_pgd_at(model, anomaly_generator, train_loader, optimizer, criterion, cfg, device,
                       scaler=None, use_amp=False, amp_dtype=torch.bfloat16):
    """Standard PGD min-max adversarial training on the clean supervised loss."""
    model.train()
    use_scaler = scaler is not None and scaler.is_enabled()
    total, n = 0.0, 0
    ps = cfg["patch_size"]
    for bi, batch in enumerate(train_loader):
        if cfg["max_train_batches"] and bi >= cfg["max_train_batches"]:
            break
        clean = batch[0].to(device)
        bs, n_patches = clean.size(0), (clean.shape[-1] // ps) ** 2
        aug, aug_masks = anomaly_generator(clean.cpu(), batch[3])
        aug = aug.to(device)
        pm = _patch_labels(aug_masks, ps, cfg["patch_label_rule"]).to(device)
        optimizer.zero_grad(set_to_none=True)
        loss_val = 0.0
        for x, y, m in ((clean, torch.zeros(bs, dtype=torch.long, device=device), torch.zeros(bs, n_patches, device=device)),
                        (aug, torch.ones(bs, dtype=torch.long, device=device), pm)):
            batches = [x]
            if cfg["adv_train"]:
                batches.append(generate_pgd_adversarial(model, x, y, m, epsilon=cfg["epsilon_train"],
                                                        steps=cfg["step_train"], mode=cfg["mode"]))
            for im in batches:
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                    sub = criterion(model(im), y, m) * (0.5 / len(batches))
                _backward(sub, scaler, use_scaler)
                loss_val += float(sub.item())
        _clip_and_step(optimizer, scaler, use_scaler, model, cfg["clip_grad"])
        total += loss_val * bs
        n += bs
    return {"loss_total": total / max(n, 1)}


def _run_dir(cfg) -> str:
    run_name = cfg.get("run_name") or f"{cfg['model_name']}_{cfg['training_mode']}"
    return os.path.join(cfg["checkpoint_dir"], "runs", run_name, f"{cfg['dataset']}_{cfg['class_name']}")


def run_adversarial_training(config: dict):
    """Trains one class and writes last/ema checkpoints + config + metrics + DONE into a run directory."""
    cfg = {**DEFAULT_CONFIG, **config}
    for k in ("dataset", "class_name", "model_name", "training_mode", "training_type"):
        cfg[k] = str(cfg[k]).lower()
    set_seed(cfg["seed"])
    device = cfg["device"]
    if torch.cuda.is_available() and "cuda" in str(device):
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    # RAMP has its own beta (--ramp_beta). The merged config always contains "beta", so the
    # previous `"beta" not in config` test never selected ramp_beta.
    raw_beta = cfg["ramp_beta"] if cfg["training_mode"] == "ramp" else cfg["beta"]
    if cfg["training_mode"] == "ramp":
        cfg["training_type"] = "ramp"
    if cfg["class_adaptive_beta"]:
        print("[WARNING] --class_adaptive_beta uses a per-class beta table tuned on TEST results; "
              "results of this run are not a clean held-out evaluation.", flush=True)
    beta = get_class_beta(cfg["dataset"], cfg["class_name"], raw_beta, adaptive=cfg["class_adaptive_beta"])
    run_dir = _run_dir(cfg)
    os.makedirs(run_dir, exist_ok=True)
    done_marker = os.path.join(run_dir, "DONE")
    if os.path.exists(done_marker):
        os.remove(done_marker)  # re-training invalidates the previous result
    cfg_dump = {k: (v if isinstance(v, (int, float, str, bool, list, type(None))) else str(v)) for k, v in cfg.items()}
    cfg_dump["beta_effective"] = beta
    with open(os.path.join(run_dir, "config.json"), "w") as fh:
        json.dump(cfg_dump, fh, indent=2)

    print("=" * 75)
    print(f"TRAINING {cfg['model_name'].upper()} | {cfg['dataset']}/{cfg['class_name']} | mode={cfg['training_mode']}")
    print(f"run_dir={run_dir}")
    print(f"beta={beta} inner_obj={cfg['inner_obj']} lambdas(img,patch,score)=({cfg['lambda_img']},"
          f"{cfg['lambda_patch']},{cfg['lambda_score']}) reg={cfg['use_attention_reg']}:{cfg['reg_type']}*{cfg['reg_alpha']}"
          f" detach_clean={cfg['detach_clean_target']} ema={cfg['ema']} gen={cfg['anomaly_gen']}"
          f" inner_mode={'train' if cfg['inner_train_mode'] else 'eval'} adaptive_beta={cfg['class_adaptive_beta']}"
          f" rank={cfg['rank_weight']}(m={cfg['rank_margin']}) adv_bce={cfg['adv_bce_weight']}")
    inner = cfg["ramp_inner_obj"] if cfg["training_mode"] == "ramp" else cfg["inner_obj"]
    if cfg["rank_weight"] > 0 and not any(t in inner for t in ("detection", "threat")):
        print(f"[WARNING] rank_weight > 0 but the training attack ('{inner}') does not target the detection "
              "score; the ranking loss will be trained against a weak adversary.", flush=True)
    print(f"epochs={cfg['epochs']} bs={cfg['train_batch_size']} lr={cfg['lr']} opt={cfg['optimizer']} "
          f"eps={cfg['epsilon_train'] * 255:.1f}/255 steps={cfg['step_train']} pretrained={cfg['pretrained']} seed={cfg['seed']}"
          + (f" backbone={cfg['dino_hf_path']} freeze={cfg['dino_freeze']}" if cfg["model_name"] in ("dino", "patchguard") else ""))
    print("=" * 75, flush=True)

    train_loader, test_loader = get_dataloader(
        dataset_name=cfg["dataset"], class_name=cfg["class_name"], data_dir=cfg["data_dir"],
        image_size=cfg["image_size"], train_batch_size=cfg["train_batch_size"],
        test_batch_size=cfg["test_batch_size"], num_workers=cfg["num_workers"], seed=cfg["seed"])

    model = get_model(model_name=cfg["model_name"], training_type=cfg["training_type"], mode=cfg["mode"],
                      num_classes=cfg["num_classes"], image_size=cfg["image_size"], device=device,
                      gradient_checkpointing=cfg["gradient_checkpointing"], pretrained=cfg["pretrained"],
                      pretrained_path=cfg["pretrained_path"], triage_mode=cfg["triage_mode"],
                      wrn_normalize=cfg["wrn_normalize"], wrn_trainable_from=cfg["wrn_trainable_from"],
                      dino_hf_path=cfg["dino_hf_path"], dino_freeze=cfg["dino_freeze"])
    if cfg["use_attention_reg"] and not getattr(model, "supports_attention_reg", False) \
            and cfg["model_name"] in ("dino", "patchguard"):
        print("[WARNING] attention regularizer disabled: the backbone is frozen (dino_freeze=backbone).", flush=True)

    groups = get_parameter_groups(model, weight_decay=cfg["weight_decay"])
    if cfg["optimizer"].lower() == "sgd":
        optimizer = optim.SGD(groups, lr=cfg["lr"], momentum=0.9, nesterov=True)
    else:
        optimizer = optim.AdamW(groups, lr=cfg["lr"])
    eta_min = cfg["lr"] * cfg["lr_min_factor"] if cfg["lr_min_factor"] > 0 else 1e-6
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg["epochs"], eta_min=eta_min)
    generator = make_anomaly_generator(cfg["anomaly_gen"], cfg["dataset"], cfg["class_name"], cfg["seed"])
    aux_pool = AuxNormalPool(cfg["aux_data_path"], cfg["aux_fraction"], seed=cfg["seed"]) \
        if (cfg["aux_data_path"] and cfg["aux_fraction"] > 0) else None

    use_amp = bool(cfg["use_amp"]) and "cuda" in str(device)
    amp_dtype = torch.bfloat16 if (cfg["amp_dtype"] == "bfloat16" and torch.cuda.is_available()
                                   and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler('cuda', enabled=(use_amp and amp_dtype == torch.float16))

    batches_per_epoch = len(train_loader) if not cfg["max_train_batches"] else min(len(train_loader), cfg["max_train_batches"])
    ema = EMA(model, cfg["ema_decay"], int(cfg["ema_warmup_frac"] * cfg["epochs"] * batches_per_epoch)) \
        if (cfg["ema"] and cfg["training_mode"] != "pgd_at") else None
    criterion = UnifiedLoss(mode=cfg["mode"], label_smoothing=cfg["ls"], pos_weight=cfg["pos_weight"]) \
        if cfg["training_mode"] == "pgd_at" else None

    metrics_path = os.path.join(run_dir, "metrics.jsonl")
    open(metrics_path, "w").close()
    t_start, step = time.time(), 0
    for epoch in range(1, cfg["epochs"] + 1):
        if cfg["training_mode"] == "pgd_at":
            ep = train_epoch_pgd_at(model, generator, train_loader, optimizer, criterion, cfg, device,
                                    scaler, use_amp, amp_dtype)
        else:
            ep, step = train_epoch(model, ema, generator, aux_pool, train_loader, optimizer, cfg, beta,
                                   device, step, scaler, use_amp, amp_dtype)
        scheduler.step()
        ep.update({"epoch": epoch, "lr": scheduler.get_last_lr()[0], "minutes": round((time.time() - t_start) / 60, 2)})
        with open(metrics_path, "a") as fh:
            fh.write(json.dumps(ep) + "\n")
        if epoch == 1 or epoch % 10 == 0 or epoch == cfg["epochs"]:
            keys = ("loss_total", "head_ce", "patch_bce", "robust_img", "robust_patch", "robust_score", "lp_loss",
                    "reg_loss", "rank_loss", "adv_bce", "clean_pair_auroc", "adv_pair_auroc")
            msg = " ".join(f"{k}={ep[k]:.4f}" for k in keys if k in ep)
            collapse = ""
            std = ep.get("anom/adv_maxlogit_std", ep.get("adv_maxlogit_std", 1.0))
            gap = ep.get("anom/img_kl_gap_to_uniform", ep.get("img_kl_gap_to_uniform", 1.0))
            if std < 0.05 or gap < 0.02:
                collapse = "  [COLLAPSE? adversarial outputs input-independent]"
            print(f"Epoch [{epoch:03d}/{cfg['epochs']:03d}] {msg} lr={ep['lr']:.2e}{collapse}", flush=True)
        if epoch % cfg["save_checkpoint_interval"] == 0 or epoch == cfg["epochs"]:
            torch.save(model.model.state_dict(), os.path.join(run_dir, "last.pth"))
            if ema is not None:
                torch.save(ema.model.model.state_dict(), os.path.join(run_dir, "ema.pth"))
            if cfg["keep_epoch_ckpts"]:
                torch.save(model.model.state_dict(), os.path.join(run_dir, f"epoch_{epoch:03d}.pth"))

    print(f"\nTraining completed in {(time.time() - t_start) / 60:.2f} minutes.", flush=True)

    if cfg["eval_clean"]:
        evals = {"last": model}
        if ema is not None:
            evals["ema"] = ema.model
        for name, m in evals.items():
            try:
                res = m.evaluate_dataloader(test_loader, top_k=cfg["top_k_patch"])
                print(f"[{cfg['class_name'].upper()} - {name.upper()}] Img AUROC: {res.get('image_auroc', 0):.2f}% | "
                      f"Pix AUROC: {res.get('pixel_auroc', 0):.2f}% | oracle-threshold acc: {res.get('accuracy', 0):.2f}%")
                with open(os.path.join(run_dir, f"clean_eval_{name}.json"), "w") as fh:
                    json.dump(res, fh, indent=2)
            except Exception as e:  # evaluation must not lose a finished run
                print(f"[WARNING] clean evaluation of {name} failed: {e}")

    with open(done_marker, "w") as fh:
        fh.write(time.strftime("%Y-%m-%d %H:%M:%S") + "\n")
    del model, ema, train_loader, test_loader
    cleanup_gpu()
    return os.path.join(run_dir, "last.pth")
