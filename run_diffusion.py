"""
CLI Driver: Train Diffusion Model and Generate Auxiliary Data Pool
===================================================================
Executes Stage 1 of the DM-Improves-AT pipeline on VisA and MVTec AD:
1. Trains a self-contained Gaussian Diffusion U-Net on normal class images.
2. Generates an auxiliary pool of high-fidelity synthetic nominal images via DDIM.
3. Exports to a structured .npz file (e.g. data/diffusion_data/visa_candle_aux.npz).

Usage:
    python run_diffusion.py --dataset visa --class_name candle --epochs 50 --generate_samples 2000
    python run_diffusion.py --dataset visa --class_name candle --skip_train --generate_samples 2000
"""

import os
import argparse
import torch

from configs.default_config import DEFAULT_CONFIG, add_common_cli_arguments, parse_and_merge_config
from datasets.utils import get_dataloader
from models.diffusion_unet import build_diffusion_unet
from training.diffusion_engine import (
    GaussianDiffusion,
    train_diffusion_model,
    generate_and_export_aux_pool
)
from utils import resolve_target_classes, cleanup_gpu, print_banner, print_class_header


def main():
    parser = argparse.ArgumentParser(
        description="Train Diffusion Model & Generate Auxiliary Data for DM-Improves-AT"
    )
    parser = add_common_cli_arguments(parser)
    parser.add_argument("--generate_samples", type=int, default=2000,
                        help="Number of synthetic images to generate into .npz pool.")
    parser.add_argument("--out_dir", type=str, default="data/diffusion_data",
                        help="Directory to export generated .npz auxiliary pool.")
    parser.add_argument("--skip_train", action="store_true",
                        help="Skip training and use existing checkpoint for generation.")
    args = parser.parse_args()
    config = parse_and_merge_config(args)

    dataset = config.get("dataset", "visa").lower()
    target_classes = resolve_target_classes(config, args.classes)
    device = config.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    out_dir = args.out_dir
    checkpoint_dir = config.get("checkpoint_dir", "checkpoints")
    batch_size = config.get("batch_size", 16)
    image_size = config.get("image_size", 224)

    print_banner("STAGE 1: DIFFUSION GENERATIVE ENGINE (DM-IMPROVES-AT)", {
        "Dataset": f"{dataset.upper()} | Target Classes ({len(target_classes)}): {target_classes}",
        "Params": f"Epochs: {config.get('epochs', 50)} | Gen Samples: {args.generate_samples} | DDIM Steps: {config.get('ddim_steps', 25)}",
        "Device": f"{device} | Output Dir: {out_dir}",
    })

    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(checkpoint_dir, exist_ok=True)

    for idx, cls in enumerate(target_classes, start=1):
        print_class_header(idx, len(target_classes), f"DIFFUSION CLASS: {cls}")

        ckpt_path = os.path.join(checkpoint_dir, f"diffusion_{dataset}_{cls}_generator.pth")
        npz_out_path = os.path.join(out_dir, f"{dataset}_{cls}_aux.npz")

        model = build_diffusion_unet(in_channels=3, out_channels=3, base_channels=64, device=device)
        diffusion = GaussianDiffusion(timesteps=1000, beta_schedule="cosine", device=device)

        if not args.skip_train:
            train_loader, _ = get_dataloader(
                dataset_name=dataset, class_name=cls,
                data_dir=config.get("data_dir", "data"), image_size=image_size,
                train_batch_size=batch_size, test_batch_size=batch_size, num_workers=2
            )
            model = train_diffusion_model(
                model=model, dataloader=train_loader, diffusion=diffusion,
                epochs=config.get("epochs", 50), lr=config.get("lr", 1e-4),
                device=device, checkpoint_path=ckpt_path
            )
        else:
            if os.path.exists(ckpt_path):
                print(f"Loading pre-trained diffusion checkpoint from {ckpt_path}")
                model.load_state_dict(torch.load(ckpt_path, map_location=device))
            else:
                print(f"Warning: Checkpoint {ckpt_path} not found. Proceeding with initialized model.")

        if args.generate_samples > 0:
            generate_and_export_aux_pool(
                model=model, diffusion=diffusion, output_npz_path=npz_out_path,
                num_samples=args.generate_samples, batch_size=batch_size,
                image_size=image_size, ddim_steps=config.get("ddim_steps", 25), device=device
            )

        print(f"Auxiliary pool for {cls} ready at: {npz_out_path}")
        cleanup_gpu()

    print_banner("STAGE 1 DIFFUSION PROCESS COMPLETED FOR ALL TARGET CLASSES")


if __name__ == "__main__":
    main()
