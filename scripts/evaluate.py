#!/usr/bin/env python3
"""
Evaluate DefectVision autoencoder on the labeled cable test set.

Usage:
    python scripts/evaluate.py
    python scripts/evaluate.py --threshold 0.015
    python scripts/evaluate.py --optimal-threshold
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.eval_report import print_evaluation_summary  # noqa: E402
from src.evaluate import evaluate_model  # noqa: E402
from src.utils import load_config  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate DefectVision cable autoencoder.")
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to config.yaml",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Override reconstruction error threshold",
    )
    parser.add_argument(
        "--optimal-threshold",
        action="store_true",
        help="Search for optimal F1 threshold on test set",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    results = evaluate_model(
        config,
        threshold_override=args.threshold,
        use_optimal_threshold=args.optimal_threshold,
    )
    print_evaluation_summary(results, config)


if __name__ == "__main__":
    main()
