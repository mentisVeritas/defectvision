#!/usr/bin/env python3
"""
Prepare MVTec AD cable data: split train/good into train/val, copy test set unchanged.

Usage:
    python scripts/prepare_data.py
"""

from __future__ import annotations

import argparse
import random
import shutil
import sys
from pathlib import Path

# Allow running from project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import load_config, resolve_path  # noqa: E402

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _collect_images(directory: Path) -> list[Path]:
    """Collect all image files under a directory."""
    paths: list[Path] = []
    for ext in IMAGE_EXTENSIONS:
        paths.extend(directory.glob(f"*{ext}"))
        paths.extend(directory.glob(f"*{ext.upper()}"))
    return sorted(set(paths))


def _copy_files(files: list[Path], dest_dir: Path) -> None:
    """Copy image files to destination, preserving filenames."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    for src in files:
        shutil.copy2(src, dest_dir / src.name)


def _copy_tree(src: Path, dest: Path) -> None:
    """Copy an entire directory tree."""
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(src, dest)


def prepare_data(config: dict, seed: int = 42) -> None:
    """
    Split MVTec train/good into train/val and mirror test set to processed/.

    Args:
        config: Loaded configuration dictionary.
        seed: Random seed for reproducible train/val split.
    """
    category = config["data"]["category"]
    train_split = config["data"]["train_split"]

    raw_root = resolve_path(config["data"]["raw_dir"]) / category
    # Fallback: MVTec folder placed directly under data/ (without raw/ subfolder)
    if not raw_root.exists():
        alt_root = resolve_path("data") / category
        if alt_root.exists():
            raw_root = alt_root
            print(f"Using alternate raw path: {raw_root}")

    processed_root = resolve_path(config["data"]["processed_dir"]) / category

    raw_train_good = raw_root / "train" / "good"
    raw_test = raw_root / "test"

    if not raw_train_good.exists():
        raise FileNotFoundError(
            f"Expected MVTec train/good at {raw_train_good}. "
            f"Download MVTec AD and place '{category}' under data/raw/."
        )

    if not raw_test.exists():
        raise FileNotFoundError(f"Expected MVTec test set at {raw_test}.")

    # Collect and split good training images
    good_images = _collect_images(raw_train_good)
    if not good_images:
        raise FileNotFoundError(f"No images found in {raw_train_good}.")

    random.seed(seed)
    random.shuffle(good_images)
    split_idx = int(len(good_images) * train_split)
    train_files = good_images[:split_idx]
    val_files = good_images[split_idx:]

    print(f"Category: {category}")
    print(f"Total good training images: {len(good_images)}")
    print(f"  → Train: {len(train_files)} ({train_split:.0%})")
    print(f"  → Val:   {len(val_files)} ({1 - train_split:.0%})")

    # Write processed train/val good splits
    train_dest = processed_root / "train" / "good"
    val_dest = processed_root / "val" / "good"
    test_dest = processed_root / "test"

    if processed_root.exists():
        shutil.rmtree(processed_root)

    _copy_files(train_files, train_dest)
    _copy_files(val_files, val_dest)
    _copy_tree(raw_test, test_dest)

    test_good = _collect_images(test_dest / "good")
    defect_dirs = [d for d in test_dest.iterdir() if d.is_dir() and d.name != "good"]
    defect_count = sum(len(_collect_images(d)) for d in defect_dirs)

    print(f"Test good images: {len(test_good)}")
    print(f"Test defect images: {defect_count} ({len(defect_dirs)} defect types)")
    print(f"Processed data saved to: {processed_root}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare MVTec AD cable for DefectVision.")
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to config.yaml (default: config.yaml)",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    prepare_data(config)


if __name__ == "__main__":
    main()
