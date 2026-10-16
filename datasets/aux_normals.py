"""
Generated ("auxiliary") normal images for DM-Improves-AT-style training (Phase 6)
================================================================================
AuxNormalPool replaces a fraction of each normal training batch with generated normals.
Generated images have no foreground masks, so an all-ones foreground is used for them
(pseudo-anomalies may then land on background -- a known limitation).

check_pool_quality() is a gate that should pass before a pool is used. It compares
  * median Laplacian variance (high-frequency energy) of generated vs real images
  * Frechet distance of DINOv2 CLS features: FD(generated, real_A) vs FD(real_B, real_A)
The pool shipped in data/diffusion_data fails the first check for 9 of 12 VisA classes
(2-36x the real high-frequency energy), so it is not used by default.

    python -m datasets.aux_normals --pool data/diffusion_data/visa_candle_aux.npz --class_name candle
"""

import argparse
import os
from typing import Optional

import cv2
import numpy as np
import torch
from PIL import Image


def _load_pool(path: str) -> torch.Tensor:
    if path.endswith(".npz"):
        z = np.load(path, mmap_mode="r")
        arr = np.asarray(z["image"], dtype=np.float32)
        if arr.max() > 1.5:
            arr = arr / 255.0
        return torch.from_numpy(arr)
    files = sorted(f for f in os.listdir(path) if f.lower().endswith((".png", ".jpg", ".jpeg")))
    imgs = [np.asarray(Image.open(os.path.join(path, f)).convert("RGB"), dtype=np.float32) / 255.0 for f in files]
    return torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).contiguous()


class AuxNormalPool:
    def __init__(self, path: str, fraction: float, seed: int = 42):
        if not 0.0 < fraction < 1.0:
            raise ValueError("aux_fraction must be in (0, 1)")
        self.images = _load_pool(path)
        self.fraction = fraction
        self.gen = torch.Generator().manual_seed(seed)

    def mix(self, clean: torch.Tensor, fg: torch.Tensor):
        bs = clean.size(0)
        n_aux = int(round(self.fraction * bs))
        if n_aux == 0:
            return clean, fg
        idx = torch.randint(0, len(self.images), (n_aux,), generator=self.gen)
        aux = self.images[idx].to(clean.device, clean.dtype)
        if aux.shape[-2:] != clean.shape[-2:]:
            aux = torch.nn.functional.interpolate(aux, size=clean.shape[-2:], mode="bilinear", align_corners=False)
        fg_aux = torch.ones((n_aux,) + tuple(fg.shape[1:]), dtype=fg.dtype)
        return torch.cat([clean[: bs - n_aux], aux]), torch.cat([fg[: bs - n_aux], fg_aux])


def _lapvar(img: torch.Tensor) -> float:
    a = (img.permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)
    return float(cv2.Laplacian(cv2.cvtColor(a, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var())


@torch.no_grad()
def _dino_feats(imgs: torch.Tensor, device: str) -> np.ndarray:
    import timm
    m = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=224).to(device).eval()
    mu = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    sd = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    out = []
    for i in range(0, len(imgs), 32):
        x = imgs[i:i + 32].to(device)
        out.append(m((x - mu) / sd).float().cpu())
    return torch.cat(out).numpy().astype(np.float64)


def _frechet(a: np.ndarray, b: np.ndarray) -> float:
    from scipy import linalg
    mu1, mu2 = a.mean(0), b.mean(0)
    s1, s2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    covmean, _ = linalg.sqrtm(s1 @ s2, disp=False)
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2 * np.real(covmean)))


def check_pool_quality(pool_path: str, real: torch.Tensor, n: int = 200, device: Optional[str] = None,
                       max_lap_ratio: float = 1.5, max_fd_ratio: float = 2.0) -> dict:
    """real: [M, 3, 224, 224] real normal training images in [0, 1] (M >= 2n recommended)."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    gen = _load_pool(pool_path)
    g = gen[torch.randperm(len(gen))[:n]]
    perm = torch.randperm(len(real))
    ra, rb = real[perm[: len(real) // 2]], real[perm[len(real) // 2:]]
    lap_ratio = float(np.median([_lapvar(x) for x in g]) / np.median([_lapvar(x) for x in ra]))
    fa, fb, fg = _dino_feats(ra, device), _dino_feats(rb, device), _dino_feats(g, device)
    fd_gen, fd_real = _frechet(fg, fa), _frechet(fb, fa)
    res = {"lap_ratio": round(lap_ratio, 2), "fd_gen_vs_real": round(fd_gen, 2), "fd_real_vs_real": round(fd_real, 2),
           "fd_ratio": round(fd_gen / max(fd_real, 1e-8), 2)}
    res["pass"] = bool(lap_ratio <= max_lap_ratio and res["fd_ratio"] <= max_fd_ratio)
    return res


def main():
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from datasets.utils import get_dataloader
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--dataset", default="visa")
    ap.add_argument("--class_name", required=True)
    ap.add_argument("--n", type=int, default=200)
    args = ap.parse_args()
    loader, _ = get_dataloader(args.dataset, args.class_name, train_batch_size=64, num_workers=4)
    real = torch.cat([b[0] for _, b in zip(range(8), loader)])
    print(check_pool_quality(args.pool, real, n=args.n))


if __name__ == "__main__":
    main()
