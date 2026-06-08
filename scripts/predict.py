#!/usr/bin/env python3
"""
Single-image anomaly prediction with optional heatmap overlay save.

Usage:
    python scripts/predict.py --image path/to/image.jpg
    python scripts/predict.py --image path/to/image.jpg --save
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.augmentation import denormalize, get_val_test_transforms  # noqa: E402
from src.model import build_model  # noqa: E402
from src.evaluate import resolve_anomaly_threshold  # noqa: E402
from src.utils import (  # noqa: E402
    compute_reconstruction_error,
    generate_heatmap,
    get_device,
    get_score_settings,
    load_checkpoint,
    load_config,
    load_threshold_json,
    overlay_heatmap,
    parse_threshold_setting,
    resolve_path,
)


def get_inference_threshold(config: dict, model, device, override: float | None = None) -> float:
    """Resolve threshold for predict/app (CLI > config > saved json > val auto)."""
    if override is not None:
        return override
    setting = parse_threshold_setting(config.get("app", {}).get("threshold", "auto"))
    if setting != "auto":
        return float(setting)
    saved = load_threshold_json()
    if saved is not None:
        return saved
    threshold, _ = resolve_anomaly_threshold(config, model, device, section="app")
    return threshold


def predict_image(
    image_path: str,
    config: dict,
    threshold: float | None = None,
    save: bool = False,
    output_path: str | None = None,
) -> dict:
    """
    Run anomaly detection on a single image.

    Returns:
        Dictionary with label, confidence, error, and visualization arrays.
    """
    device = get_device(config.get("training", {}).get("device", "auto"))
    model_path = resolve_path(config["app"]["model_path"])

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}. Train the model first.")

    model = build_model(config).to(device)
    load_checkpoint(model_path, model)
    model.eval()

    threshold = get_inference_threshold(config, model, device, threshold)

    transform = get_val_test_transforms(config)
    image = Image.open(image_path).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        reconstructed = model(tensor)

    orig_cpu = tensor[0].cpu()
    recon_cpu = reconstructed[0].cpu()
    score_cfg = get_score_settings(config)
    error = compute_reconstruction_error(
        orig_cpu,
        recon_cpu,
        method=score_cfg["method"],
        topk_percent=score_cfg["topk_percent"],
    )
    is_defect = error >= threshold
    label = "DEFECT" if is_defect else "GOOD"

    # Confidence: distance from threshold, normalized to [0, 100]
    confidence = min(abs(error - threshold) / (threshold + 1e-8) * 100, 100.0)

    orig_display = denormalize(orig_cpu).permute(1, 2, 0).numpy()
    recon_display = denormalize(recon_cpu).permute(1, 2, 0).numpy()
    heatmap = generate_heatmap(orig_display, recon_display)
    overlay = overlay_heatmap(orig_display, heatmap)

    result = {
        "label": label,
        "is_defect": is_defect,
        "error": error,
        "threshold": threshold,
        "confidence": confidence,
        "original": orig_display,
        "reconstructed": recon_display,
        "heatmap": heatmap,
        "overlay": overlay,
    }

    print(f"Result: {label}")
    print(f"Reconstruction error: {error:.6f} (threshold: {threshold:.6f})")
    print(f"Confidence: {confidence:.1f}%")

    if save:
        out = Path(output_path) if output_path else Path(image_path).with_name(
            Path(image_path).stem + "_prediction.png"
        )
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        axes[0].imshow(orig_display)
        axes[0].set_title("Original")
        axes[0].axis("off")
        axes[1].imshow(recon_display)
        axes[1].set_title("Reconstructed")
        axes[1].axis("off")
        axes[2].imshow(overlay)
        axes[2].set_title(f"{label} — error: {error:.4f}")
        axes[2].axis("off")
        plt.tight_layout()
        plt.savefig(out, dpi=150)
        plt.close()
        print(f"Saved visualization to: {out}")

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict defect on a single image.")
    parser.add_argument("--image", type=str, required=True, help="Path to input image")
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
        "--save",
        action="store_true",
        help="Save output visualization with heatmap overlay",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output path when --save is used",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    predict_image(
        args.image,
        config,
        threshold=args.threshold,
        save=args.save,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
