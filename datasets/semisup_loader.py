"""
Semi-Supervised Synthetic Data Pipeline (DM-Improves-AT)
========================================================
Faithfully adapts core/data/semisup.py from Wang et al. (ICML 2023) to stream
labeled dataset images (VisA / MVTec) alongside auxiliary diffusion-generated
samples loaded from structured .npz pools at a specified ratio (e.g. 70% aux).
"""

import os
import numpy as np
import torch
import torch.utils.data as data
from typing import List, Tuple, Optional


class SemiSupervisedSampler(data.Sampler):
    """
    Balanced batch sampler combining real and auxiliary diffusion samples.
    Ported directly from DM-Improves-AT (Wang et al., 2023 / Carmon et al., 2019).
    
    In every batch of size B:
      - (1 - unsup_fraction) * B samples are drawn from sup_inds (real dataset).
      - unsup_fraction * B samples are drawn from unsup_inds (diffusion pool).
    """
    def __init__(self,
                 sup_inds: List[int],
                 unsup_inds: List[int],
                 batch_size: int = 16,
                 unsup_fraction: float = 0.7,
                 num_batches: Optional[int] = None):
        super().__init__(None)
        if unsup_fraction is None or unsup_fraction <= 0.0 or len(unsup_inds) == 0:
            self.sup_inds = sup_inds
            self.unsup_inds = []
            self.unsup_fraction = 0.0
            self.sup_batch_size = batch_size
            self.unsup_batch_size = 0
        else:
            self.sup_inds = sup_inds
            self.unsup_inds = unsup_inds
            self.unsup_fraction = unsup_fraction
            self.unsup_batch_size = int(batch_size * unsup_fraction)
            self.sup_batch_size = batch_size - self.unsup_batch_size

        self.batch_size = batch_size

        if num_batches is not None:
            self.num_batches = num_batches
        else:
            # Number of batches determined by covering the real supervised dataset
            self.num_batches = int(np.ceil(len(self.sup_inds) / max(1, self.sup_batch_size)))

    def __iter__(self):
        batch_counter = 0
        sup_len = len(self.sup_inds)
        unsup_len = len(self.unsup_inds)

        while batch_counter < self.num_batches:
            # Shuffle supervised real indices
            sup_perm = torch.randperm(sup_len).tolist()
            sup_shuffled = [self.sup_inds[i] for i in sup_perm]

            for k in range(0, sup_len, self.sup_batch_size):
                if batch_counter >= self.num_batches:
                    break

                batch = sup_shuffled[k: k + self.sup_batch_size]

                # Fill the rest of the batch with random auxiliary diffusion samples
                if self.unsup_batch_size > 0 and unsup_len > 0:
                    needed = self.batch_size - len(batch)
                    rand_unsup_idx = torch.randint(0, unsup_len, (needed,), dtype=torch.int64).tolist()
                    batch.extend([self.unsup_inds[i] for i in rand_unsup_idx])

                # Shuffle within the batch so real and aux are interleaved
                np.random.shuffle(batch)
                yield batch
                batch_counter += 1

    def __len__(self) -> int:
        return self.num_batches


class SemiSupervisedDataset(data.Dataset):
    """
    Combined Dataset joining a real base dataset (VisA / MVTec) with an auxiliary
    diffusion .npz pool. Supports indexing transparently across both domains.
    """
    def __init__(self,
                 base_dataset: data.Dataset,
                 aux_data_filename: Optional[str] = None,
                 aux_take_amount: Optional[int] = None,
                 seed: int = 42):
        super().__init__()
        self.base_dataset = base_dataset
        self.real_len = len(base_dataset)
        self.sup_indices = list(range(self.real_len))
        self.unsup_indices = []
        self.aux_images = None
        self.aux_labels = None

        if aux_data_filename is not None and os.path.exists(aux_data_filename):
            print(f"Loading auxiliary diffusion dataset from: {aux_data_filename}")
            aux = np.load(aux_data_filename)
            raw_images = aux["image"]  # Expected [N, 3, H, W] in [0, 1] or uint8
            raw_labels = aux["label"] if "label" in aux else np.zeros(len(raw_images), dtype=np.int64)

            # Convert to float32 [0, 1] if uint8
            if raw_images.dtype == np.uint8:
                raw_images = raw_images.astype(np.float32) / 255.0

            if aux_take_amount is not None and aux_take_amount < len(raw_images):
                rng = np.random.RandomState(seed)
                take_idx = rng.choice(len(raw_images), aux_take_amount, replace=False)
                raw_images = raw_images[take_idx]
                raw_labels = raw_labels[take_idx]

            self.aux_images = torch.from_numpy(raw_images).float()
            self.aux_labels = torch.from_numpy(raw_labels).long()
            num_aux = len(self.aux_images)

            self.unsup_indices = list(range(self.real_len, self.real_len + num_aux))
            print(f"Loaded {num_aux} auxiliary diffusion samples. Total combined: {len(self)}")
        elif aux_data_filename is not None:
            print(f"Warning: Auxiliary file '{aux_data_filename}' not found. Training with real dataset only.")

    def __len__(self) -> int:
        num_aux = len(self.unsup_indices)
        return self.real_len + num_aux

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
            (image, label, mask, foreground_mask, is_aux)
            - is_aux: 0 for real dataset sample, 1 for diffusion auxiliary sample.
        """
        if idx < self.real_len:
            item = self.base_dataset[idx]
            img, label, mask, fg_mask = item[0], item[1], item[2], item[3]
            lbl = label.clone().detach().long() if torch.is_tensor(label) else torch.tensor(label, dtype=torch.long)
            is_aux = torch.tensor(0, dtype=torch.long)
            return img, lbl, mask, fg_mask, is_aux
        else:
            aux_idx = idx - self.real_len
            img = self.aux_images[aux_idx]
            label = self.aux_labels[aux_idx]
            # Spatial masks for nominal diffusion samples (0 defect, all foreground)
            h, w = img.shape[-2], img.shape[-1]
            mask = torch.zeros((h, w), dtype=torch.float32)
            fg_mask = torch.ones((h, w), dtype=torch.float32)
            is_aux = torch.tensor(1, dtype=torch.long)
            return img, label, mask, fg_mask, is_aux


def get_semisup_dataloader(base_dataset: data.Dataset,
                           aux_data_filename: Optional[str] = None,
                           batch_size: int = 16,
                           unsup_fraction: float = 0.7,
                           num_workers: int = 2,
                           aux_take_amount: Optional[int] = None,
                           seed: int = 42) -> data.DataLoader:
    """
    Constructs a semi-supervised DataLoader with balanced sampling between
    real samples and diffusion-generated auxiliary samples.
    """
    dataset = SemiSupervisedDataset(
        base_dataset=base_dataset,
        aux_data_filename=aux_data_filename,
        aux_take_amount=aux_take_amount,
        seed=seed
    )

    sampler = SemiSupervisedSampler(
        sup_inds=dataset.sup_indices,
        unsup_inds=dataset.unsup_indices,
        batch_size=batch_size,
        unsup_fraction=unsup_fraction
    )

    dataloader = data.DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=(num_workers > 0),
        prefetch_factor=2 if num_workers > 0 else None
    )
    return dataloader
