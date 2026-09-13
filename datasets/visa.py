"""
VisA (Visual Anomaly) Dataset Loader
===================================
Supports training on normal industrial visual samples with foreground masks,
and testing on normal and anomalous samples with defect ground truth masks.
"""

import os
import random
from PIL import Image
import torch
import torch.utils.data as data
from torchvision import transforms


class VisADataset(data.Dataset):
    """
    PyTorch Dataset for the Visual Anomaly (VisA) benchmark.
    Returns: (image, label, mask, foreground_mask)
      - image: [3, H, W] float tensor in [0, 1]
      - label: 0 for normal, 1 for anomalous
      - mask: [H, W] float binary mask (0 = normal, 1 = defect)
      - foreground_mask: [H, W] float binary mask of object bounds
    """
    def __init__(self,
                 path: str,
                 class_name: str,
                 split: str = 'train',
                 size: int = 224,
                 seed: int = 42,
                 transform=None,
                 mask_transform=None):
        super().__init__()
        self.class_name = class_name
        self.split = split
        self.size = size

        self.path_normal = os.path.join(path, class_name, "Data", "Images", "Normal")
        self.path_anomaly = os.path.join(path, class_name, "Data", "Images", "Anomaly")
        self.foreground_mask_path = os.path.join(path, class_name, "Data", "Images", "foreground_mask")

        self.transform = transform or transforms.Compose([
            transforms.Resize((size, size), transforms.InterpolationMode.LANCZOS),
            transforms.ToTensor()
        ])
        self.mask_transform = mask_transform or transforms.Compose([
            transforms.Resize((size, size), transforms.InterpolationMode.NEAREST),
            transforms.ToTensor()
        ])

        self.data = []
        normal_test = []

        # VisA partition: normal images without foreground masks are held out for testing
        if os.path.exists(self.path_normal):
            for img_file in sorted(os.listdir(self.path_normal)):
                if img_file.lower().endswith(('.jpg', '.jpeg', '.png')):
                    fg_path = os.path.join(self.foreground_mask_path, img_file)
                    if not os.path.exists(fg_path):
                        normal_test.append(img_file)

        if split == 'train':
            if os.path.exists(self.path_normal):
                for img_file in sorted(os.listdir(self.path_normal)):
                    if img_file.lower().endswith(('.jpg', '.jpeg', '.png')) and img_file not in normal_test:
                        img_path = os.path.join(self.path_normal, img_file)
                        fg_path = os.path.join(self.foreground_mask_path, img_file)
                        self.data.append((img_path, None, fg_path if os.path.exists(fg_path) else None))
        elif split == 'test':
            # Held-out normal test samples
            for img_file in normal_test:
                img_path = os.path.join(self.path_normal, img_file)
                self.data.append((img_path, None, None))

            # Anomalous test samples with masks
            if os.path.exists(self.path_anomaly):
                for img_file in sorted(os.listdir(self.path_anomaly)):
                    if img_file.lower().endswith(('.jpg', '.jpeg', '.png')):
                        img_path = os.path.join(self.path_anomaly, img_file)
                        # Mask path replacing 'Images' with 'Masks' and extension with .png
                        mask_path = img_path.replace("Images", "Masks")
                        mask_path = mask_path.rsplit('.', 1)[0] + ".png"
                        self.data.append((img_path, mask_path if os.path.exists(mask_path) else None, None))

            random.seed(seed)
            random.shuffle(self.data)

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
