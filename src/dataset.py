"""PyTorch Dataset and DataLoader factories with conservative emotion-safe augmentations."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from src import config


def build_transforms(
    image_size: int = config.IMAGE_SIZE,
) -> Tuple[transforms.Compose, transforms.Compose]:
    """Return (train_transform, eval_transform).

    Augmentations are intentionally conservative so key emotion cues
    (ears, eyes, snout, posture) are not cropped or distorted away.
    """
    train_transform = transforms.Compose(
        [
            transforms.RandomResizedCrop(
                size=(image_size, image_size),
                scale=(0.82, 1.0),
                ratio=(0.9, 1.1),
            ),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=12),
            transforms.ColorJitter(brightness=0.18, contrast=0.18, saturation=0.15, hue=0.03),
            transforms.ToTensor(),
            transforms.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD),
        ]
    )

    eval_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD),
        ]
    )
    return train_transform, eval_transform


def get_dataloaders(
    split_dir: Path = config.SPLIT_DATA_DIR,
    batch_size: int = config.DEFAULT_BATCH_SIZE,
    image_size: int = config.IMAGE_SIZE,
    num_workers: int = config.NUM_WORKERS,
    pin_memory: bool | None = None,
) -> Tuple[Dict[str, DataLoader], List[str], Dict[str, datasets.ImageFolder]]:
    """Create train/val/test DataLoaders from data/split/<split>/<class>/."""
    if pin_memory is None:
        pin_memory = torch.cuda.is_available()

    train_tf, eval_tf = build_transforms(image_size=image_size)
    transform_map = {"train": train_tf, "val": eval_tf, "test": eval_tf}

    image_datasets: Dict[str, datasets.ImageFolder] = {}
    dataloaders: Dict[str, DataLoader] = {}

    for split in ("train", "val", "test"):
        split_path = split_dir / split
        if not split_path.exists():
            raise FileNotFoundError(
                f"Split directory not found: {split_path}. "
                "Run `python -m src.curate_data` first."
            )
        ds = datasets.ImageFolder(root=str(split_path), transform=transform_map[split])
        image_datasets[split] = ds
        dataloaders[split] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(split == "train"),
            drop_last=(split == "train" and len(ds) >= batch_size),
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=(num_workers > 0),
        )

    class_names = image_datasets["train"].classes
    return dataloaders, class_names, image_datasets
