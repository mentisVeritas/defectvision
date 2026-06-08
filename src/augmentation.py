"""Image augmentation and preprocessing transforms driven by config.yaml."""

from __future__ import annotations

from typing import Any

import torchvision.transforms as T
from torchvision.transforms import InterpolationMode


def _build_augmentations(aug_cfg: dict[str, Any]) -> list:
    """Build optional augmentation transforms from config."""
    transforms: list = []

    if aug_cfg.get("horizontal_flip", False):
        transforms.append(T.RandomHorizontalFlip(p=0.5))

    if aug_cfg.get("vertical_flip", False):
        transforms.append(T.RandomVerticalFlip(p=0.5))

    rotation = aug_cfg.get("rotation", 0)
    if rotation and rotation > 0:
        transforms.append(T.RandomRotation(degrees=rotation))

    brightness = aug_cfg.get("brightness", 0.0)
    contrast = aug_cfg.get("contrast", 0.0)
    if brightness > 0 or contrast > 0:
        transforms.append(
            T.ColorJitter(
                brightness=brightness if brightness > 0 else 0,
                contrast=contrast if contrast > 0 else 0,
            )
        )

    return transforms


def get_train_transforms(config: dict[str, Any]) -> T.Compose:
    """
    Training transforms: resize, augmentations, tensor conversion, normalize.

    Augmentations are applied only during training on normal (good) images.
    """
    img_size = config["data"]["img_size"]
    aug_cfg = config.get("augmentation", {})

    return T.Compose(
        [
            T.Resize((img_size, img_size), interpolation=InterpolationMode.BILINEAR),
            *_build_augmentations(aug_cfg),
            T.ToTensor(),  # scales pixels to [0, 1] — pairs with Sigmoid decoder output
        ]
    )


def get_val_test_transforms(config: dict[str, Any]) -> T.Compose:
    """
    Validation/test transforms: resize, tensor conversion, normalize only.

    No random augmentation — evaluation must be deterministic.
    """
    img_size = config["data"]["img_size"]

    return T.Compose(
        [
            T.Resize((img_size, img_size), interpolation=InterpolationMode.BILINEAR),
            T.ToTensor(),  # [0, 1] range for deterministic eval/inference
        ]
    )


def denormalize(tensor):
    """
    Prepare tensor for visualization (already in [0, 1] after ToTensor).

    Args:
        tensor: (C, H, W) tensor in [0, 1].

    Returns:
        Tensor clipped to [0, 1].
    """
    import torch

    return tensor.clamp(0, 1)
