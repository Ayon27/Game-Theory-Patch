"""
CLI Driver: Train Diffusion Model and Generate Auxiliary Data Pool
===================================================================
Executes Stage 1 of the DM-Improves-AT pipeline on VisA and MVTec AD:
1. Trains a self-contained Gaussian Diffusion U-Net on normal class images.
2. Generates an auxiliary pool of high-fidelity synthetic nominal images via DDIM.
3. Exports to a structured .npz file (e.g. data/diffusion_data/visa_candle_aux.npz).

Usage:
    python run_diffusion.py --dataset visa --class_name candle --epochs 50 --generate_samples 2000
    python run_diffusion.py --dataset mvtec --class_name bottle --epochs 50 --generate_samples 2000
    python run_diffusion.py --dataset visa --class_name candle --skip_train --generate_samples 2000
"""

import os
import argparse
import torch

from configs.default_config import (
    DEFAULT_CONFIG,
    VISA_CLASSES,
    MVTEC_CLASSES
)
from datasets.utils import get_dataloader
from models.diffusion_unet import build_diffusion_unet
from training.diffusion_engine import (
    GaussianDiffusion,
    train_diffusion_model,
    generate_and_export_aux_pool
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train Diffusion Model & Generate Auxiliary Data for DM-Improves-AT"
    )
    parser.add_argument("--dataset", type=str, default="visa", choices=["visa", "mvtec"],
                        help="Target dataset (visa / mvtec).")
    parser.add_argument("--class_name", type=str, default="candle",
                        help="Target product class within dataset (or 'all').")
    parser.add_argument("--classes", type=str, nargs="+", default=None,
                        help="Specific list of classes to process.")
    parser.add_argument("--data_dir", type=str, default="data",
                        help="Root directory for dataset.")
    parser.add_argument("--epochs", type=int, default=50,
                        help="Epochs to train generative diffusion model.")
    parser.add_argument("--batch_size", type=int, default=16,
                        help="Batch size for diffusion training and sampling.")
    parser.add_argument("--lr", type=float, default=1e-4,
                        help="Learning rate for diffusion U-Net.")
    parser.add_argument("--image_size", type=int, default=224,
                        help="Image resolution (224x224).")
    parser.add_argument("--generate_samples", type=int, default=2000,
                        help="Number of synthetic images to generate into .npz pool.")
    parser.add_argument("--ddim_steps", type=int, default=25,
                        help="Fast deterministic DDIM sampling steps (matches EDM 25 steps).")
    parser.add_argument("--out_dir", type=str, default="data/diffusion_data",
                        help="Directory to export generated .npz auxiliary pool.")
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints",
                        help="Directory to save/load diffusion generator checkpoints.")
    parser.add_argument("--skip_train", action="store_true",
                        help="Skip training and use existing checkpoint for generation.")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu",
                        help="Device to run diffusion on.")
    return parser.parse_args()


def main():
    args = parse_args()
    dataset = args.dataset.lower()

    # Determine target classes list
    if args.classes:
        target_classes = args.classes
    elif str(args.class_name).lower() == "all":
        target_classes = VISA_CLASSES if dataset == "visa" else MVTEC_CLASSES
    else:
        target_classes = [args.class_name]

    print("=" * 75)
    print("STAGE 1: DIFFUSION GENERATIVE ENGINE (DM-IMPROVES-AT)")
    print(f"Dataset: {dataset.upper()} | Target Classes ({len(target_classes)}): {target_classes}")
    print(f"Epochs: {args.epochs} | Gen Samples: {args.generate_samples} | DDIM Steps: {args.ddim_steps}")
    print(f"Device: {args.device} | Output Dir: {args.out_dir}")
    print("=" * 75)

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.checkpoint_dir, exist_ok=True)

    for idx, cls in enumerate(target_classes, start=1):
        print("\n" + "#" * 75)
        print(f"DIFFUSION CLASS [{idx}/{len(target_classes)}]: {cls.upper()}")
        print("#" * 75)

        ckpt_path = os.path.join(args.checkpoint_dir, f"diffusion_{dataset}_{cls}_generator.pth")
        npz_out_path = os.path.join(args.out_dir, f"{dataset}_{cls}_aux.npz")

        # 1. Build Model & Process
        model = build_diffusion_unet(
            in_channels=3,
            out_channels=3,
            base_channels=64,
            device=args.device
        )
        diffusion = GaussianDiffusion(timesteps=1000, beta_schedule="cosine", device=args.device)

        # 2. Train or Load Checkpoint
        if not args.skip_train:
            train_loader, _ = get_dataloader(
                dataset_name=dataset,
                class_name=cls,
                data_dir=args.data_dir,
                image_size=args.image_size,
                train_batch_size=args.batch_size,
                test_batch_size=args.batch_size,
                num_workers=2
            )
            model = train_diffusion_model(
                model=model,
                dataloader=train_loader,
                diffusion=diffusion,
                epochs=args.epochs,
                lr=args.lr,
                device=args.device,
                checkpoint_path=ckpt_path
            )
        else:
            if os.path.exists(ckpt_path):
                print(f"Loading pre-trained diffusion checkpoint from {ckpt_path}")
                model.load_state_dict(torch.load(ckpt_path, map_location=args.device))
            else:
                print(f"Warning: Checkpoint {ckpt_path} not found. Proceeding with initialized model.")

        # 3. Generate and Export Auxiliary Pool
        if args.generate_samples > 0:
            generate_and_export_aux_pool(
                model=model,
                diffusion=diffusion,
                output_npz_path=npz_out_path,
                num_samples=args.generate_samples,
                batch_size=args.batch_size,
                image_size=args.image_size,
                ddim_steps=args.ddim_steps,
                device=args.device
            )

        print(f"Auxiliary pool for {cls} ready at: {npz_out_path}")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("\n" + "=" * 75)
    print("STAGE 1 DIFFUSION PROCESS COMPLETED FOR ALL TARGET CLASSES")
    print("=" * 75 + "\n")


if __name__ == "__main__":
    main()

