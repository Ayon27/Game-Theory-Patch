import os
import sys
import argparse
import copy
import torch
import torch.optim as optim
from tqdm import tqdm

# Add core to path
_core_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'core')
if _core_dir not in sys.path:
    sys.path.append(_core_dir)

_workspace = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_patchguard_dir = os.path.join(_workspace, 'patchguard')
if _patchguard_dir not in sys.path:
    sys.path.append(_patchguard_dir)

import seed
from config import (CLASSES, CLASS_PARTITIONS, DATASET, DATASET_DIR, LOGS_DIR,
                    BATCH_SIZE, EPOCHS, TRADES_BETA, TRADES_EPS_LINF, TRADES_EPS_L2,
                    RAMP_EPS_L1, RAMP_LAMBDA_LP, RAMP_GP_ALPHA, RAMP_STEP_TRAIN,
                    get_ckpt_dir, log)

from patchguard import PatchGuard
from utils import get_dataloader, save_model, log_loss
from loss import Loss
from pseudo_anomaly import AnomalyGenerator

from trainer import (PatchGuardModelArgs, set_seed, train_step_trades, train_step_ramp)
from defenses.ramp import gp_model_fusion


def parse_args():
    parser = argparse.ArgumentParser(description="Unified Adversarial Model Training (TRADES & RAMP)")
    parser.add_argument("--method", type=str, default="trades", choices=["trades", "ramp", "trades_l2", "trades_linf"],
                        help="Adversarial defense method to train: 'trades', 'trades_l2', or 'ramp' (default: 'trades').")
    parser.add_argument("--norm", type=str, default=None, choices=["linf", "l2"],
                        help="Perturbation norm for TRADES: 'linf' or 'l2' (default: inferred from method or 'linf').")
    parser.add_argument("--part", type=int, choices=sorted(CLASS_PARTITIONS),
                        help=f"Partition index (1-{len(CLASS_PARTITIONS)}), each handles 2 classes.")
    parser.add_argument("--classes", type=str, nargs="+", help="Specific class names to train.")
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="Number of training epochs.")
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE, help="Training batch size.")
    parser.add_argument("--lr", type=float, default=0.0008, help="Initial learning rate.")
    parser.add_argument("--lr_decay_factor", type=float, default=0.0125, help="Cosine annealing minimum LR factor.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument("--no_tqdm", action="store_false", dest="use_tqdm", default=True)

    # Attack & Method Hyperparameters
    parser.add_argument("--step_train", type=int, default=None,
                        help="Attack steps for training (default: 50 for trades, 10 for ramp).")
    parser.add_argument("--epsilon_train", "--eps", type=float, default=None, dest="epsilon_train",
                        help="Perturbation budget: Linf in 0-255 scale (default: 8.0); L2 float budget (default: 2.0).")
    parser.add_argument("--eps_l2", type=float, default=None,
                        help="Explicit L2 perturbation budget in float scale (e.g. 1.5, 3.0, 5.0). Automatically sets --norm l2.")
    parser.add_argument("--checkpoint_dir", type=str, default=None,
                        help="Custom checkpoint directory override.")
    parser.add_argument("--beta", type=float, default=TRADES_BETA,
                        help=f"TRADES robust-term weight (default: {TRADES_BETA}).")
    parser.add_argument("--ramp_eps_l1", type=float, default=RAMP_EPS_L1,
                        help=f"RAMP L1 perturbation budget (default: {RAMP_EPS_L1}).")
    parser.add_argument("--ramp_lambda_lp", type=float, default=RAMP_LAMBDA_LP,
                        help=f"RAMP logit pairing weight (default: {RAMP_LAMBDA_LP}).")
    parser.add_argument("--ramp_gp_alpha", type=float, default=RAMP_GP_ALPHA,
                        help=f"RAMP Geometric Parameter (GP) fusion alpha (default: {RAMP_GP_ALPHA}).")
    parser.add_argument("--log_file", type=str, default=None, help="Custom log file path.")
    return parser.parse_args()


def log_components(epoch, class_name, stats, filepath):
    with open(filepath, "a") as f:
        parts = " ".join(f"{k}={v:.6f}" for k, v in stats.items())
        f.write(f"Epoch {epoch} [{class_name}] components : {parts}\n")


def train_single_class_trades(cls, args, target_dir, log_file, device):
    tag = f"l2_eps{args.epsilon_train:.1f}_pgd{args.step_train}" if args.norm == "l2" else f"pgd{args.step_train}"
    ckpt_subdir = os.path.join(target_dir, f"checkpoints_{DATASET}_{cls}_{tag}")
    os.makedirs(ckpt_subdir, exist_ok=True)
    loss_log_path = os.path.join(ckpt_subdir, f"loss_log_{DATASET}_{cls}.txt")
    open(loss_log_path, "w").close()

    model_args = PatchGuardModelArgs()
    model = PatchGuard(model_args, device).to(device)

    train_loader, _ = get_dataloader(
        model_args.image_size, DATASET_DIR, DATASET, cls,
        args.batch_size, args.batch_size, 2, args.seed
    )

    optimizer = optim.AdamW(model.parameters(), lr=args.lr)
    lr_scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * args.lr_decay_factor)
    criterion = Loss("KL_divergence", device, model.num_patches)
    anomaly_generator = AnomalyGenerator(DATASET, cls, args.seed)

    generator = torch.Generator(device=device)
    generator.manual_seed(args.seed)

    eps_display = f"{args.epsilon_train:.3f}" if args.norm == "l2" else f"{args.epsilon_train * 255:.1f}/255"
    log(f"TRADES [{args.norm.upper()}] training | eps={eps_display} steps={args.step_train} beta={args.beta}", log_file)

    it = tqdm(range(args.epochs), disable=not args.use_tqdm, desc=f"TRADES {args.norm.upper()} [{cls}]")
    for epoch in it:
        total_loss, stats = train_step_trades(
            model, anomaly_generator, train_loader, optimizer, criterion,
            use_reg=True, device=device, beta=args.beta, step_train=args.step_train,
            eps_train=args.epsilon_train, generator=generator, norm=args.norm, use_tqdm=args.use_tqdm
        )
        lr_scheduler.step()
        it.set_postfix(loss=total_loss, nat=stats["natural"], rob_kl=stats["kl"])
        log_loss(epoch, total_loss, loss_log_path)
        log_components(epoch, cls, stats, loss_log_path)

        if epoch == 0 or (epoch + 1) % 50 == 0 or (epoch + 1) == args.epochs:
            log(f"Epoch {epoch+1}/{args.epochs} - Loss: {total_loss:.4f} (Nat: {stats['natural']:.4f}, KL: {stats['kl']:.4f})", log_file)

    if args.norm == "l2":
        eps_tag = f"eps{args.epsilon_train:.1f}"
        final_path_eps = os.path.join(target_dir, f"patchguard_{DATASET}_{cls}_{eps_tag}.pth")
        save_model(model, final_path_eps)
        final_path_std = os.path.join(target_dir, f"patchguard_{DATASET}_{cls}.pth")
        if not os.path.exists(final_path_std) or os.path.realpath(final_path_std) != os.path.realpath(final_path_eps):
            try:
                if os.path.exists(final_path_std):
                    os.remove(final_path_std)
                os.link(final_path_eps, final_path_std)
            except Exception:
                save_model(model, final_path_std)
        log(f"Model saved to: {final_path_eps} (and {final_path_std})", log_file)
    else:
        final_path = os.path.join(target_dir, f"patchguard_{DATASET}_{cls}.pth")
        save_model(model, final_path)
        log(f"Model saved to: {final_path}", log_file)


def train_single_class_ramp(cls, args, target_dir, log_file, device):
    ckpt_subdir = os.path.join(target_dir, f"checkpoints_{DATASET}_{cls}_ramp{args.step_train}")
    os.makedirs(ckpt_subdir, exist_ok=True)
    loss_log_path = os.path.join(ckpt_subdir, f"loss_log_{DATASET}_{cls}.txt")
    open(loss_log_path, "w").close()

    model_args = PatchGuardModelArgs()
    model_adv = PatchGuard(model_args, device).to(device)
    model_nat = PatchGuard(model_args, device).to(device)
    model_nat.load_state_dict(copy.deepcopy(model_adv.state_dict()))

    train_loader, _ = get_dataloader(
        model_args.image_size, DATASET_DIR, DATASET, cls,
        args.batch_size, args.batch_size, 2, args.seed
    )

    optimizer_adv = optim.AdamW(model_adv.parameters(), lr=args.lr)
    lr_sched_adv = optim.lr_scheduler.CosineAnnealingLR(optimizer_adv, T_max=args.epochs, eta_min=args.lr * args.lr_decay_factor)

    optimizer_nat = optim.AdamW(model_nat.parameters(), lr=args.lr)
    lr_sched_nat = optim.lr_scheduler.CosineAnnealingLR(optimizer_nat, T_max=args.epochs, eta_min=args.lr * args.lr_decay_factor)

    criterion = Loss("KL_divergence", device, model_adv.num_patches)
    anomaly_generator = AnomalyGenerator(DATASET, cls, args.seed)

    log(f"RAMP training | eps_inf={args.epsilon_train * 255:.1f}/255 eps_l1={args.ramp_eps_l1} "
        f"steps={args.step_train} lambda_lp={args.ramp_lambda_lp} gp_alpha={args.ramp_gp_alpha}", log_file)

    it = tqdm(range(args.epochs), disable=not args.use_tqdm, desc=f"RAMP [{cls}]")
    for epoch in it:
        total_loss, stats = train_step_ramp(
            model_adv, model_nat, anomaly_generator, train_loader,
            optimizer_adv, optimizer_nat, criterion, use_reg=True, device=device,
            step_train=args.step_train, eps_inf=args.epsilon_train,
            eps_l1=args.ramp_eps_l1, lambda_lp=args.ramp_lambda_lp, use_tqdm=args.use_tqdm
        )
        lr_sched_adv.step()
        lr_sched_nat.step()

        gp_model_fusion(model_nat, model_adv, alpha=args.ramp_gp_alpha)

        it.set_postfix(loss=total_loss, max=stats["loss_max"], kl=stats["loss_kl"], l1=f"{stats['pct_l1']:.1f}%")
        log_loss(epoch, total_loss, loss_log_path)
        log_components(epoch, cls, stats, loss_log_path)

        if epoch == 0 or (epoch + 1) % 50 == 0 or (epoch + 1) == args.epochs:
            log(f"Epoch {epoch+1}/{args.epochs} - Loss: {total_loss:.4f} (Max: {stats['loss_max']:.4f}, KL: {stats['loss_kl']:.4f}, L1: {stats['pct_l1']:.1f}%)", log_file)

    final_path = os.path.join(target_dir, f"patchguard_{DATASET}_{cls}.pth")
    save_model(model_adv, final_path)
    log(f"Model saved to: {final_path}", log_file)


def main():
    args = parse_args()
    set_seed(args.seed)

    if args.eps_l2 is not None:
        args.method = "trades_l2"
        args.norm = "l2"
        args.epsilon_train = args.eps_l2

    # Reconcile method and norm
    if args.method == "trades_l2" or (args.norm and args.norm.lower() == "l2"):
        args.method = "trades_l2"
        args.norm = "l2"
    elif args.method in ["trades", "trades_linf"]:
        args.norm = "linf" if args.norm is None else args.norm.lower()
        args.method = "trades"
    else:  # ramp
        args.norm = "linf"

    if args.step_train is None:
        args.step_train = 10 if args.method == "ramp" else 50

    if args.epsilon_train is None:
        args.epsilon_train = TRADES_EPS_L2 if args.norm == "l2" else (TRADES_EPS_LINF / 255.0)
    else:
        if args.norm == "linf" and args.epsilon_train > 1.0:
            args.epsilon_train /= 255.0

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

    if args.checkpoint_dir:
        target_dir = args.checkpoint_dir
    else:
        target_dir = get_ckpt_dir("adversarial", args.method, eps=args.epsilon_train if args.norm == "l2" else None)

    method_tag = f"trades_l2_eps{args.epsilon_train:.1f}" if args.norm == "l2" else args.method
    if args.log_file:
        log_file = args.log_file
    else:
        log_file = os.path.join(LOGS_DIR, f"train_adv_{method_tag}_{part_str}.log")

    os.makedirs(os.path.dirname(os.path.abspath(log_file)), exist_ok=True)
    with open(log_file, "w") as f:
        f.write("")

    eps_str = f"{args.epsilon_train:.3f}" if args.norm == "l2" else f"{args.epsilon_train * 255:.1f}/255"
    log("=" * 60, log_file)
    log(f"STARTING ADVERSARIAL MODEL TRAINING ({DATASET.upper()} {args.method.upper()} {part_str.upper()})", log_file)
    log(f"Norm: {args.norm.upper()} | Budget: {eps_str} | Steps: {args.step_train}", log_file)
    log(f"Classes to train: {target_classes}", log_file)
    log(f"Target Checkpoint Dir: {target_dir}", log_file)
    log("=" * 60, log_file)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    failed_classes = []

    for cls in target_classes:
        log(f"\nTraining Class: {cls} with {args.method.upper()}", log_file)
        try:
            if "trades" in args.method:
                train_single_class_trades(cls, args, target_dir, log_file, device)
            else:
                train_single_class_ramp(cls, args, target_dir, log_file, device)
        except Exception as e:
            log(f"Training FAILED for class: {cls}. Error: {e}", log_file)
            import traceback
            log(traceback.format_exc(), log_file)
            failed_classes.append(cls)

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    log("\n" + "=" * 60, log_file)
    log(f"ADVERSARIAL TRAINING ({args.method.upper()}) COMPLETED", log_file)
    log("=" * 60, log_file)

    if failed_classes:
        sys.exit(1)


if __name__ == "__main__":
    main()
