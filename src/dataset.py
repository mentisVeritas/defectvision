"""PyTorch datasets and DataLoader factories for DefectVision."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from src.augmentation import get_train_transforms, get_val_test_transforms
from src.utils import resolve_path, get_device, should_pin_memory

# Supported image extensions for MVTec AD
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _collect_images(directory: Path) -> list[Path]:
    """Recursively collect image paths under a directory."""
    if not directory.exists():
        return []
    paths = []
    for ext in IMAGE_EXTENSIONS:
        paths.extend(directory.rglob(f"*{ext}"))
        paths.extend(directory.rglob(f"*{ext.upper()}"))
    return sorted(set(paths))


def get_processed_paths(config: dict[str, Any]) -> dict[str, Path]:
    """Build processed dataset directory paths from config."""
    category = config["data"]["category"]
    processed_root = resolve_path(config["data"]["processed_dir"])
    category_root = processed_root / category

    return {
        "root": category_root,
        "train": category_root / "train" / "good",
        "val": category_root / "val" / "good",
        "test": category_root / "test",
    }


class TrainDataset(Dataset):
    """
    Training dataset — loads ONLY normal (good) images.

    Used for unsupervised autoencoder training; no defect labels required.
    """

    def __init__(self, image_paths: list[Path], transform=None):
        self.image_paths = image_paths
        self.transform = transform

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        path = self.image_paths[idx]
        image = Image.open(path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image


class TestDataset(Dataset):
    """
    Test dataset — loads all test images with binary labels.

    Label 0 = good (test/good/), Label 1 = any defect subfolder.
    """

    def __init__(
        self,
        samples: list[tuple[Path, int, str]],
        transform=None,
    ):
        """
        Args:
            samples: List of (path, label, defect_type) tuples.
            transform: Optional torchvision transform.
        """
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, str]:
        path, label, defect_type = self.samples[idx]
        image = Image.open(path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label, defect_type


def build_test_samples(test_root: Path) -> list[tuple[Path, int, str]]:
    """Scan test directory and assign labels from folder names."""
    samples: list[tuple[Path, int, str]] = []

    if not test_root.exists():
        return samples

    for subdir in sorted(test_root.iterdir()):
        if not subdir.is_dir():
            continue
        defect_type = subdir.name
        label = 0 if defect_type == "good" else 1
        for img_path in _collect_images(subdir):
            samples.append((img_path, label, defect_type))

    return samples


def create_train_dataloader(
    config: dict[str, Any],
    shuffle: bool = True,
) -> DataLoader:
    """DataLoader for training on good images only."""
    paths = get_processed_paths(config)
    train_paths = _collect_images(paths["train"])
    if not train_paths:
        raise FileNotFoundError(
            f"No training images found in {paths['train']}. "
            "Run scripts/prepare_data.py first."
        )

    device_pref = config.get("training", {}).get("device", "auto")
    pin_memory = should_pin_memory(get_device(device_pref, log=False))

    dataset = TrainDataset(train_paths, transform=get_train_transforms(config))
    return DataLoader(
        dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=shuffle,
        num_workers=0,
        pin_memory=pin_memory,
    )


def create_val_dataloader(
    config: dict[str, Any],
    shuffle: bool = False,
) -> DataLoader:
    """DataLoader for validation on held-out good images."""
    paths = get_processed_paths(config)
    val_paths = _collect_images(paths["val"])
    if not val_paths:
        raise FileNotFoundError(
            f"No validation images found in {paths['val']}. "
            "Run scripts/prepare_data.py first."
        )

    device_pref = config.get("training", {}).get("device", "auto")
    pin_memory = should_pin_memory(get_device(device_pref, log=False))

    dataset = TrainDataset(val_paths, transform=get_val_test_transforms(config))
    return DataLoader(
        dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=shuffle,
        num_workers=0,
        pin_memory=pin_memory,
    )


def create_test_dataloader(
    config: dict[str, Any],
    shuffle: bool = False,
) -> DataLoader:
    """DataLoader for labeled test set (good + defective)."""
    paths = get_processed_paths(config)
    samples = build_test_samples(paths["test"])
    if not samples:
        raise FileNotFoundError(
            f"No test images found in {paths['test']}. "
            "Run scripts/prepare_data.py first."
        )

    device_pref = config.get("training", {}).get("device", "auto")
    pin_memory = should_pin_memory(get_device(device_pref, log=False))

    dataset = TestDataset(samples, transform=get_val_test_transforms(config))
    return DataLoader(
        dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=shuffle,
        num_workers=0,
        pin_memory=pin_memory,
    )
