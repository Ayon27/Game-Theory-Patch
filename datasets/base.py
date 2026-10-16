"""
Base Anomaly Dataset Class
==========================
Shared dataset abstraction for VisA and MVTec benchmark datasets.
Handles image reading, spatial mask transformations, and foreground parsing.
"""

import os
from PIL import Image
import torch
import torch.utils.data as data
from torchvision import transforms


class BaseAnomalyDataset(data.Dataset):
    """
    Abstract base dataset for industrial anomaly benchmarks (VisA, MVTec).
    Subclasses populate `self.data` with tuples of:
        (image_path, mask_path_or_None, foreground_path_or_None)

    Returns:
        (image, label, mask, foreground_mask)
          - image: [3, H, W] float tensor normalized to [0, 1]
          - label: 0 for normal, 1 for anomalous
          - mask: [H, W] float binary mask (0 = normal, 1 = defect)
          - foreground_mask: [H, W] float binary mask of object bounds
    """
    def __init__(self, size: int = 224, transform=None, mask_transform=None):
        super().__init__()
        self.size = size
        self.data = []
        self.transform = transform or transforms.Compose([
            transforms.Resize((size, size), transforms.InterpolationMode.LANCZOS),
            transforms.ToTensor()
        ])
        self.mask_transform = mask_transform or transforms.Compose([
            transforms.Resize((size, size), transforms.InterpolationMode.NEAREST),
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_path, mask_path, fg_path = self.data[idx]
        image = Image.open(img_path).convert('RGB')
        image = self.transform(image)

        if mask_path and os.path.exists(mask_path):
            mask_img = Image.open(mask_path).convert('RGB')
            mask = self.mask_transform(mask_img)
            mask = (1.0 - torch.all(mask == 0, dim=0).float())
            label = 1
        else:
            _, h, w = image.shape
            mask = torch.zeros((h, w), dtype=torch.float32)
            label = 0

        _, h, w = image.shape
        if fg_path and os.path.exists(fg_path):
            fg_img = Image.open(fg_path).convert('L').resize((self.size, self.size), Image.NEAREST)
            foreground_mask = transforms.ToTensor()(fg_img).squeeze(0)
        else:
            foreground_mask = torch.ones((h, w), dtype=torch.float32)

        return image, label, mask, foreground_mask
