"""
MVTec AD Dataset Loader
=======================
Supports unsupervised training on normal images with foreground masks,
and evaluation on normal + anomalous test images with ground-truth pixel masks.
"""

import os
import random
from .base import BaseAnomalyDataset


class MVTecDataset(BaseAnomalyDataset):
    """
    PyTorch Dataset for the MVTec Anomaly Detection benchmark.
    Returns: (image, label, mask, foreground_mask)
      - image: [3, H, W] float tensor in [0, 1]
      - label: 0 for normal (good), 1 for anomalous
      - mask: [H, W] float binary mask (0 = normal, 1 = defect)
      - foreground_mask: [H, W] float binary mask of object bounds
    """
    FG_CLASSES = {
        'bottle', 'cable', 'capsule', 'hazelnut', 'metal_nut',
        'pill', 'screw', 'toothbrush', 'zipper'
    }

    def __init__(self,
                 path: str,
                 class_name: str,
                 split: str = 'train',
                 size: int = 224,
                 seed: int = 42,
                 transform=None,
                 mask_transform=None):
        super().__init__(size=size, transform=transform, mask_transform=mask_transform)
        self.path = os.path.join(path, class_name)
        self.class_name = class_name
        self.split = split
        self.has_fg_mask = class_name in self.FG_CLASSES

        normal_dir = os.path.join(self.path, split, "good")
        fg_mask_path = os.path.join(self.path, split, "foreground_mask") if (split == 'train' and self.has_fg_mask) else None

        if os.path.exists(normal_dir):
            for img_file in sorted(os.listdir(normal_dir)):
                if img_file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif')):
                    img_path = os.path.join(normal_dir, img_file)
                    fg_path = os.path.join(fg_mask_path, img_file) if (fg_mask_path and os.path.exists(os.path.join(fg_mask_path, img_file))) else None
                    self.data.append((img_path, None, fg_path))

        if split == 'test':
            test_dir = os.path.join(self.path, "test")
            if os.path.exists(test_dir):
                anomaly_dirs = [
                    os.path.join(test_dir, entry)
                    for entry in sorted(os.listdir(test_dir))
                    if os.path.isdir(os.path.join(test_dir, entry)) and entry != "good"
                ]
                for d in anomaly_dirs:
                    for img_file in sorted(os.listdir(d)):
                        if img_file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif')):
                            img_path = os.path.join(d, img_file)
                            # Ground truth mask naming in MVTec: ground_truth/<defect_type>/<img_num>_mask.png
                            mask_path = img_path.replace("test", "ground_truth")
                            parts = mask_path.rsplit('.', 1)
                            mask_path = f"{parts[0]}_mask.{parts[1]}"
                            self.data.append((img_path, mask_path if os.path.exists(mask_path) else None, None))

            random.seed(seed)
            random.shuffle(self.data)
