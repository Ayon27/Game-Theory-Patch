"""
Dataset & Spatial Evaluation Utilities
======================================
Provides patchification, spatial patch labeling, dataset loader creation,
and Image-level & Pixel-level AUROC computation.
"""

import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from scipy.ndimage import gaussian_filter
from sklearn.metrics import roc_auc_score

from .mvtec import MVTecDataset
from .visa import VisADataset
from .semisup_loader import get_semisup_dataloader


def patchify(x: torch.Tensor, patch_size: int = 14) -> torch.Tensor:
    """
    Slices an image or mask tensor into a grid of non-overlapping patches.
    Args:
        x: [B, C, H, W] or [B, H, W] tensor
        patch_size: spatial side length of each patch
    Returns:
        patches: [B, num_patches, C, patch_size, patch_size]
    """
    if x.dim() == 3:
        x = x.unsqueeze(1)
    bs, c, h, w = x.shape
    unfold = torch.nn.Unfold(kernel_size=patch_size, stride=patch_size)
    # unfold output: [B, C * patch_size * patch_size, num_patches]
    unfolded = unfold(x)
    num_patches = (h // patch_size) * (w // patch_size)
    patches = unfolded.view(bs, c, patch_size, patch_size, num_patches).permute(0, 4, 1, 2, 3)
    return patches


def label_patch(patchified_masks: torch.Tensor) -> torch.Tensor:
    """
    Determines if each patch contains any anomalous pixel.
    Args:
        patchified_masks: [B, num_patches, C, patch_size, patch_size]
    Returns:
        labels: [B, num_patches] float binary tensor (0.0 = normal, 1.0 = anomaly)
    """
    return torch.any(patchified_masks > 0.0, dim=(2, 3, 4)).float()


def get_dataloader(dataset_name: str,
                   class_name: str,
                   data_dir: str = "data",
                   image_size: int = 224,
                   train_batch_size: int = 16,
                   test_batch_size: int = 16,
                   num_workers: int = 2,
                   seed: int = 42,
                   max_samples: int = -1,
                   aux_data_filename: str = None,
                   unsup_fraction: float = 0.7):
    """
    Constructs PyTorch DataLoaders for train and test splits of VisA or MVTec.
    Supports semi-supervised auxiliary diffusion data stream when aux_data_filename is provided.
    """
    dataset_name = dataset_name.lower()
    if dataset_name == "mvtec":
        dataset_cls = MVTecDataset
        data_path = os.path.join(data_dir, "MVTec") if not os.path.exists(os.path.join(data_dir, class_name)) else data_dir
    elif dataset_name == "visa":
        dataset_cls = VisADataset
        data_path = os.path.join(data_dir, "VisA") if not os.path.exists(os.path.join(data_dir, class_name)) else data_dir
    else:
        raise ValueError(f"Unknown dataset '{dataset_name}'. Must be 'visa' or 'mvtec'.")

    train_set = dataset_cls(
        path=data_path,
        class_name=class_name,
        split='train',
        size=image_size,
        seed=seed
    )
    test_set = dataset_cls(
        path=data_path,
        class_name=class_name,
        split='test',
        size=image_size,
        seed=seed
    )

    if max_samples > 0 and len(test_set) > max_samples:
        indices = list(range(min(max_samples, len(test_set))))
        test_set = Subset(test_set, indices)

    if aux_data_filename is not None and os.path.exists(aux_data_filename):
        train_loader = get_semisup_dataloader(
            base_dataset=train_set,
            aux_data_filename=aux_data_filename,
            batch_size=train_batch_size,
            unsup_fraction=unsup_fraction,
            num_workers=num_workers,
            seed=seed
        )
    else:
        train_loader = DataLoader(
            train_set,
            batch_size=train_batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=(num_workers > 0),
            prefetch_factor=2 if num_workers > 0 else None
        )

    test_loader = DataLoader(
        test_set,
        batch_size=test_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )

    return train_loader, test_loader


def get_auc(test_scores: list,
            test_labels: list,
            test_masks: list,
            patches_per_side: int = 16,
            sigma: int = 4,
            radius: int = 5,
            top_k: int = 3):
    """
    Calculates Image-level AUROC and Pixel-level AUROC from patch anomaly scores.
    Args:
        test_scores: list of [B, num_patches] tensors
        test_labels: list of [B] or [B, 1] ground truth image-level labels
        test_masks: list of [B, H, W] ground truth pixel masks
    Returns:
        image_auroc (float), pixel_auroc (float)
    """
    scores = torch.cat(test_scores, dim=0)
    image_labels = torch.cat(test_labels, dim=0).view(-1).cpu().numpy()

    # Image-level anomaly score: mean of top-k highest patch scores
    k_actual = min(top_k, scores.shape[1])
    topk_vals, _ = torch.topk(scores, k=k_actual, dim=1)
    pred_image_scores = torch.mean(topk_vals, dim=1).cpu().numpy()

    try:
        image_auroc = float(roc_auc_score(image_labels, pred_image_scores))
    except ValueError:
        image_auroc = 0.5

    # Pixel-level AUROC: interpolate spatial patch scores to pixel resolution
    masks = torch.cat(test_masks, dim=0)
    patch_grid = scores.reshape(-1, patches_per_side, patches_per_side)
    pixel_scores = F.interpolate(
        patch_grid.unsqueeze(1),
        size=(masks.shape[-2], masks.shape[-1]),
        mode='bilinear',
        align_corners=False
    ).squeeze(1).cpu().numpy()

    # Apply Gaussian smoothing over spatial axes (1, 2)
    smoothed_pixels = gaussian_filter(pixel_scores, sigma=sigma, radius=radius, axes=(1, 2))
    gt_masks_flat = masks.view(-1).cpu().numpy()
    pred_pixels_flat = smoothed_pixels.reshape(-1)

    try:
        pixel_auroc = float(roc_auc_score(gt_masks_flat, pred_pixels_flat))
    except ValueError:
        pixel_auroc = 0.5

    return image_auroc, pixel_auroc
