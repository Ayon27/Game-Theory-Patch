"""
Pseudo-Anomaly Generator for VisA and MVTec
===========================================
Synthesizes realistic anomaly patches with Perlin noise, rotations,
color jitters, and elastic distortions for semi-supervised anomaly detection
and adversarial training.
"""

import math
import random
import numpy as np
import cv2
import torch
from PIL import Image
from torchvision import transforms
from scipy.ndimage import gaussian_filter

# Spatial patch size bounds for anomaly generation (min_size, max_size)
BOUNDS = {
    "mvtec": {
        "toothbrush": (14, 39), "cable": (14, 65), "screw": (9, 35),
        "transistor": (14, 86), "capsule": (14, 39), "bottle": (14, 65),
        "hazelnut": (14, 65), "metal_nut": (14, 65), "pill": (14, 39),
        "zipper": (14, 65), "wood": (14, 86), "carpet": (14, 86),
        "grid": (14, 86), "leather": (14, 86), "tile": (14, 86)
    },
    "visa": {
        "candle": (14, 86), "capsules": (6, 86), "cashew": (10, 86),
        "chewinggum": (14, 86), "fryum": (6, 15), "macaroni1": (14, 86),
        "macaroni2": (14, 86), "pcb1": (14, 86), "pcb2": (14, 86),
        "pcb3": (14, 86), "pcb4": (14, 86), "pipe_fryum": (14, 86)
    }
}


class RandomAugmentations:
    def __init__(self, seed=None):
        self.seed = seed
        self.num_augmentations = {'light': 1, 'medium': 2, 'heavy': 3}

    def gaussian_blur(self, img, level='medium'):
        radius = {'light': 1, 'medium': 3, 'heavy': 5}[level]
        return cv2.GaussianBlur(img, (radius * 2 + 1, radius * 2 + 1), 0)

    def swirl_distortion(self, img, level='medium'):
        h, w = img.shape[:2]
        center = (w // 2, h // 2)
        strength = {'light': 0.5, 'medium': 1.0, 'heavy': 1.5}[level]
        # Simple swirl via coordinate warping
        y, x = np.mgrid[0:h, 0:w]
        x_c, y_c = x - center[0], y - center[1]
        r = np.sqrt(x_c**2 + y_c**2)
        theta = np.arctan2(y_c, x_c) + strength * np.exp(-r / (w / 2))
        x_new = np.clip(center[0] + r * np.cos(theta), 0, w - 1).astype(np.float32)
        y_new = np.clip(center[1] + r * np.sin(theta), 0, h - 1).astype(np.float32)
        return cv2.remap(img, x_new, y_new, cv2.INTER_LINEAR)

    def color_transformation(self, img, level='medium'):
        factor = {'light': 0.1, 'medium': 0.3, 'heavy': 0.5}[level]
        delta = np.random.uniform(-factor * 255, factor * 255, size=img.shape)
        return np.clip(img.astype(np.float32) + delta, 0, 255).astype(np.uint8)

    def apply(self, image_pil, level='medium'):
        img_np = np.array(image_pil)
        aug_fns = [self.gaussian_blur, self.swirl_distortion, self.color_transformation]
        n_aug = random.randint(1, self.num_augmentations[level])
        chosen = random.sample(aug_fns, min(n_aug, len(aug_fns)))
        for fn in chosen:
            img_np = fn(img_np, level)
        return Image.fromarray(img_np)


class AnomalyGenerator:
    """
    Pastes distorted, rotated, or noise-augmented pseudo-defect patches
    onto normal background objects using foreground mask coordinates.
    """
    def __init__(self, dataset_name: str, class_name: str, seed: int = 42):
        self.dataset_name = dataset_name.lower()
        self.class_name = class_name.lower()
        self.random_augmentor = RandomAugmentations(seed)

        bounds_map = BOUNDS.get(self.dataset_name, {})
        self.lower_bound, self.upper_bound = bounds_map.get(self.class_name, (14, 86))

    def sample_patch_size(self, max_w, max_h):
        upper_w = max(self.lower_bound + 1, min(self.upper_bound, max_w))
        upper_h = max(self.lower_bound + 1, min(self.upper_bound, max_h))
        w = random.randint(self.lower_bound, upper_w)
        h = random.randint(self.lower_bound, upper_h)
        return w, h

    def __call__(self, imgs: torch.Tensor, foreground_masks: torch.Tensor):
        """
        Synthesizes pseudo-anomalies on a batch of clean images.
        imgs: [B, 3, H, W] in [0, 1]
        foreground_masks: [B, H, W] or [B, 1, H, W] in [0, 1]
        Returns:
            augmented_imgs: [B, 3, H, W]
            augmented_masks: [B, 1, H, W]
        """
        bs, _, h, w = imgs.shape
        augmented_imgs = []
        augmented_masks = []

        for i in range(bs):
            img_pil = transforms.ToPILImage()(imgs[i].cpu())
            fg = foreground_masks[i].cpu().squeeze()
            if fg.dim() == 2:
                fg_np = fg.numpy()
            else:
                fg_np = np.ones((h, w), dtype=np.float32)

            coords = np.column_stack(np.where(fg_np > 0.5))
            if len(coords) < 10:
                coords = np.column_stack(np.where(np.ones((h, w)) > 0))

            # Pick source coordinate and patch size
            idx1 = random.randint(0, len(coords) - 1)
            y1, x1 = coords[idx1]
            patch_w, patch_h = self.sample_patch_size(w - x1, h - y1)
            patch_w = max(4, min(patch_w, w - x1))
            patch_h = max(4, min(patch_h, h - y1))

            # Pick target destination coordinate
            idx2 = random.randint(0, len(coords) - 1)
            y2, x2 = coords[idx2]
            x2 = min(x2, w - patch_w)
            y2 = min(y2, h - patch_h)

            patch = img_pil.crop((x1, y1, x1 + patch_w, y1 + patch_h))
            patch = self.random_augmentor.apply(patch, level='medium')

            # Create binary patch mask
            mask_np = np.ones((patch_h, patch_w), dtype=np.uint8) * 255
            mask_pil = Image.fromarray(mask_np)

            # Paste onto image
            aug_img_pil = img_pil.copy()
            aug_img_pil.paste(patch, (x2, y2), mask=mask_pil)

            # Create full defect ground truth mask
            full_mask = np.zeros((h, w), dtype=np.float32)
            full_mask[y2:y2 + patch_h, x2:x2 + patch_w] = 1.0

            augmented_imgs.append(transforms.ToTensor()(aug_img_pil))
            augmented_masks.append(torch.from_numpy(full_mask).unsqueeze(0))

        return torch.stack(augmented_imgs), torch.stack(augmented_masks)
