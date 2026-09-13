"""
Gaussian Diffusion Generative Engine
====================================
Implements forward Gaussian diffusion, reverse score-matching optimization,
and accelerated DDIM (Denoising Diffusion Implicit Models) deterministic sampling
(Song et al., 2020 / Karras et al., 2022) to export auxiliary synthetic pools
in structured .npz format matching DM-Improves-AT (Wang et al., 2023).
"""

import os
import math
import time
from typing import Optional, Tuple, List, Dict
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR

from models.diffusion_unet import DiffusionUNet, build_diffusion_unet


def cosine_beta_schedule(timesteps: int, s: float = 0.008) -> torch.Tensor:
    """
    Cosine schedule as proposed in Nichol & Dhariwal (2021).
    Prevents abrupt noise degradation near t=0 and t=T.
    """
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps, dtype=torch.float64)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clamp(betas, 0.0001, 0.9999).float()


def linear_beta_schedule(timesteps: int, beta_start: float = 1e-4, beta_end: float = 0.02) -> torch.Tensor:
    """Standard linear beta schedule (Ho et al., 2020)."""
    return torch.linspace(beta_start, beta_end, timesteps, dtype=torch.float32)


class GaussianDiffusion:
    """
    Discrete-time Gaussian Diffusion process manager.
    Supports forward noising, training loss evaluation, and DDIM fast sampling.
    """
    def __init__(self,
                 timesteps: int = 1000,
                 beta_schedule: str = "cosine",
                 device: str = "cpu"):
        self.timesteps = timesteps
        self.device = device

        if beta_schedule == "cosine":
            self.betas = cosine_beta_schedule(timesteps).to(device)
        else:
            self.betas = linear_beta_schedule(timesteps).to(device)

        self.alphas = (1.0 - self.betas).to(device)
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0).to(device)
        self.alphas_cumprod_prev = F.pad(self.alphas_cumprod[:-1], (1, 0), value=1.0).to(device)

        # Calculations for diffusion q(x_t | x_0)
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
        self.log_one_minus_alphas_cumprod = torch.log(1.0 - self.alphas_cumprod)
        self.sqrt_recip_alphas_cumprod = torch.sqrt(1.0 / self.alphas_cumprod)
        self.sqrt_recipm1_alphas_cumprod = torch.sqrt(1.0 / self.alphas_cumprod - 1.0)

    def _extract(self, a: torch.Tensor, t: torch.Tensor, x_shape: Tuple[int, ...]) -> torch.Tensor:
        """Extracts scalar coefficients for batched timesteps and reshapes to broadcast."""
        b = t.shape[0]
        out = a.gather(-1, t)
        return out.reshape(b, *((1,) * (len(x_shape) - 1)))

    def q_sample(self, x_start: torch.Tensor, t: torch.Tensor, noise: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward diffusion step: Diffuses x_0 to x_t by injecting Gaussian noise.
        q(x_t | x_0) = N(x_t; sqrt(alpha_bar_t) * x_0, (1 - alpha_bar_t) * I)
        """
        if noise is None:
            noise = torch.randn_like(x_start)

        sqrt_alpha = self._extract(self.sqrt_alphas_cumprod, t, x_start.shape)
        sqrt_one_minus_alpha = self._extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape)

        x_t = sqrt_alpha * x_start + sqrt_one_minus_alpha * noise
        return x_t, noise

    def compute_loss(self, model: nn.Module, x_start: torch.Tensor) -> torch.Tensor:
        """
        Computes MSE denoising loss ||eps - eps_theta(x_t, t)||^2 on a batch.
        Images are scaled from [0, 1] to [-1, 1] for stable zero-mean diffusion.
        """
        x_norm = x_start * 2.0 - 1.0
        b = x_start.shape[0]
        t = torch.randint(0, self.timesteps, (b,), device=x_start.device).long()
        noise = torch.randn_like(x_norm)

        x_t, _ = self.q_sample(x_norm, t, noise)
        pred_noise = model(x_t, t)
        return F.mse_loss(pred_noise, noise)

    @torch.no_grad()
    def sample_ddim(self,
                    model: nn.Module,
                    shape: Tuple[int, ...],
                    steps: int = 25,
                    eta: float = 0.0,
                    device: str = "cpu") -> torch.Tensor:
        """
        Fast accelerated deterministic DDIM sampler (Song et al., 2020).
        Reduces sampling steps from 1000 down to 20-50 steps (matching EDM speed).
        """
        model.eval()
        b, c, h, w = shape

        # Build sub-sequence of timesteps
        step_ratio = self.timesteps // steps
        timesteps = torch.arange(0, self.timesteps, step_ratio, device=device).long()
        timesteps = torch.flip(timesteps, dims=[0])

        # Start from pure standard Gaussian noise
        x = torch.randn(shape, device=device)

        for i, t in enumerate(timesteps):
            t_batch = torch.full((b,), t, device=device, dtype=torch.long)
            pred_noise = model(x, t_batch)

            alpha_bar = self.alphas_cumprod[t]
            alpha_bar_prev = self.alphas_cumprod[timesteps[i + 1]] if i + 1 < len(timesteps) else torch.tensor(1.0, device=device)

            # 1. Estimate x_0
            pred_x0 = (x - torch.sqrt(1.0 - alpha_bar) * pred_noise) / torch.sqrt(alpha_bar)
            pred_x0 = torch.clamp(pred_x0, -1.0, 1.0)

            # 2. Compute variance sigma_t
            sigma = eta * torch.sqrt((1.0 - alpha_bar_prev) / (1.0 - alpha_bar) * (1.0 - alpha_bar / alpha_bar_prev)) if eta > 0.0 else 0.0

            # 3. Direction pointing to x_{t-1}
            dir_xt = torch.sqrt(torch.clamp(1.0 - alpha_bar_prev - sigma ** 2, min=0.0)) * pred_noise

            # 4. Next sample
            random_noise = torch.randn_like(x) if sigma > 0.0 else 0.0
            x = torch.sqrt(alpha_bar_prev) * pred_x0 + dir_xt + sigma * random_noise

        # Rescale from [-1, 1] back to [0, 1]
        x_out = (x + 1.0) / 2.0
        return torch.clamp(x_out, 0.0, 1.0)


def train_diffusion_model(model: DiffusionUNet,
                          dataloader,
                          diffusion: GaussianDiffusion,
                          epochs: int = 50,
                          lr: float = 1e-4,
                          device: str = "cuda",
                          checkpoint_path: Optional[str] = None) -> DiffusionUNet:
    """
    Trains the Diffusion U-Net generative model on normal training images.
    """
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    print(f"Starting Diffusion Training on normal image pool ({epochs} epochs, lr={lr})")
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        total_batches = 0
        for batch in dataloader:
            images = batch[0].to(device)
            optimizer.zero_grad()
            loss = diffusion.compute_loss(model, images)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()
            total_batches += 1

        scheduler.step()
        avg_loss = total_loss / total_batches if total_batches > 0 else 0.0
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(f"Epoch [{epoch:03d}/{epochs:03d}] - Diffusion Denoising Loss: {avg_loss:.5f}")

    if checkpoint_path is not None:
        os.makedirs(os.path.dirname(os.path.abspath(checkpoint_path)), exist_ok=True)
        torch.save(model.state_dict(), checkpoint_path)
        print(f"Saved trained Diffusion Model to {checkpoint_path}")

    elapsed = time.time() - start_time
    print(f"Diffusion model training completed in {elapsed / 60:.2f} minutes.")
    return model


def generate_and_export_aux_pool(model: DiffusionUNet,
                                 diffusion: GaussianDiffusion,
                                 output_npz_path: str,
                                 num_samples: int = 2000,
                                 batch_size: int = 16,
                                 image_size: int = 224,
                                 ddim_steps: int = 25,
                                 device: str = "cuda") -> str:
    """
    Generates num_samples synthetic nominal images via DDIM and exports to .npz format:
        {'image': np.ndarray [N, 3, H, W] in [0, 1], 'label': np.ndarray [N] (zeros)}
    Matches the data format expected by DM-Improves-AT SemiSupervisedDataset.
    """
    os.makedirs(os.path.dirname(os.path.abspath(output_npz_path)), exist_ok=True)
    model.eval()

    print(f"\nSampling {num_samples} auxiliary diffusion images (DDIM steps={ddim_steps}, batch_size={batch_size})...")
    samples_list = []
    generated = 0
    start_time = time.time()

    with torch.no_grad():
        while generated < num_samples:
            current_bs = min(batch_size, num_samples - generated)
            shape = (current_bs, 3, image_size, image_size)
            batch_imgs = diffusion.sample_ddim(model, shape, steps=ddim_steps, eta=0.0, device=device)
            # Store as float32 numpy array in [0, 1]
            samples_list.append(batch_imgs.cpu().numpy().astype(np.float32))
            generated += current_bs
            if generated % 500 == 0 or generated >= num_samples:
                print(f"  Generated {generated}/{num_samples} samples ({generated / num_samples * 100:.1f}%)")
    all_images = np.concatenate(samples_list, axis=0)
    all_labels = np.zeros(num_samples, dtype=np.int64)

    np.savez_compressed(output_npz_path, image=all_images, label=all_labels)
    elapsed = time.time() - start_time
    file_size_mb = os.path.getsize(output_npz_path) / (1024 * 1024)
    print(f"Successfully exported {num_samples} samples to: {output_npz_path} ({file_size_mb:.1f} MB in {elapsed:.1f}s)")
    return output_npz_path


def ensure_diffusion_aux_pool(dataset_name: str,
                              class_name: str,
                              data_dir: str = "data",
                              aux_data_dir: str = "data/diffusion_data",
                              checkpoint_dir: str = "checkpoints",
                              epochs: int = 50,
                              batch_size: int = 16,
                              lr: float = 1e-4,
                              image_size: int = 224,
                              generate_samples: int = 2000,
                              ddim_steps: int = 25,
                              force_generate: bool = False,
                              device: str = "cuda") -> str:
    """
    Ensures that the auxiliary diffusion .npz pool exists for the given dataset and class.
    If the pool exists and force_generate is False, returns the path immediately.
    Otherwise, automatically trains the diffusion generator (if checkpoint is missing)
    and generates synthetic nominal images via accelerated DDIM into the .npz pool.
    """
    os.makedirs(aux_data_dir, exist_ok=True)
    os.makedirs(checkpoint_dir, exist_ok=True)

    npz_out_path = os.path.join(aux_data_dir, f"{dataset_name}_{class_name}_aux.npz")
    ckpt_path = os.path.join(checkpoint_dir, f"diffusion_{dataset_name}_{class_name}_generator.pth")

    if os.path.exists(npz_out_path) and not force_generate:
        print(f"[Diffusion Pool] Found existing pool at {npz_out_path}")
        return npz_out_path

    print("\n" + "=" * 75)
    print(f"[AUTO-DIFFUSION GENERATION] Dataset: {dataset_name.upper()} | Class: {class_name}")
    print(f"Target Samples: {generate_samples} | DDIM Steps: {ddim_steps} | Epochs: {epochs}")
    print("=" * 75)

    # 1. Build Model & Diffusion Process
    model = build_diffusion_unet(
        in_channels=3,
        out_channels=3,
        base_channels=64,
        device=device
    )
    diffusion = GaussianDiffusion(timesteps=1000, beta_schedule="cosine", device=device)

    # 2. Train or Load Checkpoint
    if os.path.exists(ckpt_path) and not force_generate:
        print(f"[Auto-Diffusion] Found pre-trained diffusion checkpoint at {ckpt_path}")
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
    else:
        from datasets.utils import get_dataloader
        train_loader, _ = get_dataloader(
            dataset_name=dataset_name,
            class_name=class_name,
            data_dir=data_dir,
            image_size=image_size,
            train_batch_size=batch_size,
            test_batch_size=batch_size,
            num_workers=2
        )
        model = train_diffusion_model(
            model=model,
            dataloader=train_loader,
            diffusion=diffusion,
            epochs=epochs,
            lr=lr,
            device=device,
            checkpoint_path=ckpt_path
        )

    # 3. Generate and Export Auxiliary Pool
    if generate_samples > 0:
        generate_and_export_aux_pool(
            model=model,
            diffusion=diffusion,
            output_npz_path=npz_out_path,
            num_samples=generate_samples,
            batch_size=batch_size,
            image_size=image_size,
            ddim_steps=ddim_steps,
            device=device
        )

    # 4. Completely free Diffusion generator from VRAM before classifier training
    if 'model' in locals():
        del model
    if 'diffusion' in locals():
        del diffusion
    if 'train_loader' in locals():
        del train_loader
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return npz_out_path

