import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision.transforms import functional as TF

from src.data.dataset import CUBProcessedDataset
from src.data.transforms import get_eval_transform, get_train_transform, rgb_to_lab

ROOT = Path(__file__).resolve().parents[2]
META = ROOT / "data" / "processed" / "metadata"


# ---------------------------------------------------------------------------
# Milestone 1: Image Classification Loaders
# ---------------------------------------------------------------------------

def _make_loader(csv_name, transform, batch_size, shuffle, num_workers):
    ds = CUBProcessedDataset(
        META / csv_name,
        project_root=ROOT,
        task="classification",
        image_transform=transform,
    )
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
    )


def get_classification_loaders(batch_size=32, num_workers=4, image_size=224):
    train = _make_loader("train.csv", get_train_transform(image_size), batch_size, True, num_workers)
    val = _make_loader("validation.csv", get_eval_transform(image_size), batch_size, False, num_workers)
    test = _make_loader("test.csv", get_eval_transform(image_size), batch_size, False, num_workers)
    return train, val, test


# ---------------------------------------------------------------------------
# Milestone 2 (Task 2.1): Image Colorization Loaders
# ---------------------------------------------------------------------------

class ColorizationTransform:
    """Applies identical spatial transforms to RGB, then splits into 3-ch L input and 2-ch ab target."""

    def __init__(self, image_size: int = 224, is_train: bool = True):
        self.image_size = image_size
        self.is_train = is_train

    def __call__(self, rgb_pil):
        rgb_pil = TF.resize(rgb_pil, [self.image_size, self.image_size])

        if self.is_train and random.random() < 0.5:
            rgb_pil = TF.hflip(rgb_pil)

        rgb_tensor = TF.to_tensor(rgb_pil)  # [3, H, W] in [0, 1]
        L_norm, ab_norm = rgb_to_lab(rgb_tensor)

        # Repeat L across 3 channels so pretrained ResNet-18 accepts [B, 3, H, W]
        L_3ch = L_norm.repeat(3, 1, 1)

        return {
            "input_l": L_3ch,          # [3, 224, 224] in [-1, 1]
            "target_ab": ab_norm,      # [2, 224, 224] in [-1, 1]
            "target_rgb": rgb_tensor,  # [3, 224, 224] in [0, 1]
        }


def _color_collate(batch):
    """Top-level collate function (picklable on Windows multiprocessing)."""
    return {
        "input_l": torch.stack([b["image"]["input_l"] for b in batch]),
        "target_ab": torch.stack([b["image"]["target_ab"] for b in batch]),
        "target_rgb": torch.stack([b["image"]["target_rgb"] for b in batch]),
        "file_name": [b["file_name"] for b in batch],
    }


def _make_color_loader(csv_name: str, is_train: bool, batch_size: int, shuffle: bool, num_workers: int, image_size: int):
    tf = ColorizationTransform(image_size=image_size, is_train=is_train)
    ds = CUBProcessedDataset(
        META / csv_name,
        project_root=ROOT,
        task="classification",
        image_transform=tf,
    )
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
        collate_fn=_color_collate,
    )


def get_colorization_loaders(batch_size: int = 32, num_workers: int = 2, image_size: int = 224):
    """Build train, validation, and test DataLoaders for Task 2.1 Image Colorization."""
    train_loader = _make_color_loader("train.csv", True, batch_size, True, num_workers, image_size)
    val_loader = _make_color_loader("validation.csv", False, batch_size, False, num_workers, image_size)
    test_loader = _make_color_loader("test.csv", False, batch_size, False, num_workers, image_size)
    return train_loader, val_loader, test_loader