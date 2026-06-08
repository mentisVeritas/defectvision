#!/usr/bin/env python3
"""
Train DefectVision convolutional autoencoder on cable (good images only).

Usage:
    python scripts/train.py
    python scripts/train.py --resume
    python scripts/train.py --epochs 50
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.train import train_model  # noqa: E402
from src.utils import load_config  # noqa: E402


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s | %(message)s",
    )

    parser = argparse.ArgumentParser(description="Train DefectVision autoencoder.")
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to config.yaml",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from last checkpoint (overrides config training.resume)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override number of training epochs",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    resume = args.resume or config["training"].get("resume", False)
    if args.resume:
        print("Resume enabled via CLI flag.")

    train_model(
        config,
        resume=resume,
        epochs_override=args.epochs,
    )


if __name__ == "__main__":
    main()
