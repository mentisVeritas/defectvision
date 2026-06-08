"""Shared utilities for DefectVision: config, checkpoints, plotting, and error maps."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

logger = logging.getLogger(__name__)

# Fixed product line for this deployment (MVTec AD cable only).
PRODUCT_CATEGORY = "cable"


def get_project_root() -> Path:
    """Return the DefectVision project root (parent of ``src/``)."""
    return Path(__file__).resolve().parent.parent


def resolve_path(path: str | Path, root: Path | None = None) -> Path:
    """Resolve a config path relative to the project root."""
    p = Path(path)
    if p.is_absolute():
        return p
    base = root or get_project_root()
    return (base / p).resolve()


def get_device(preference: str = "auto", *, log: bool = True) -> torch.device:
    """
    Select the best available device: CUDA > MPS > CPU.

    When ``preference`` is not ``"auto"``, force ``cuda``, ``mps``, or ``cpu``
    (raises if the requested backend is unavailable).

    Args:
        preference: Device selection mode from config.
        log: Emit device info via logging (disable for repeated internal calls).
    """
    preference = preference.lower()

    if preference not in {"auto", "cuda", "mps", "cpu"}:
        raise ValueError(
            f"Unknown device preference '{preference}'. Use auto, cuda, mps, or cpu."
        )

    if preference == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("device='cuda' requested but CUDA is not available.")
        device = torch.device("cuda")
    elif preference == "mps":
        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            raise RuntimeError("device='mps' requested but MPS is not available.")
        device = torch.device("mps")
    elif preference == "cpu":
        device = torch.device("cpu")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    if log:
        if device.type == "cuda":
            logger.info("Device: CUDA - %s", torch.cuda.get_device_name(0))
            logger.info(
                "GPU Memory: %.2f GB",
                torch.cuda.get_device_properties(0).total_memory / 1e9,
            )
        elif device.type == "mps":
            logger.info("Device: MPS (Apple Metal Performance Shaders)")
        else:
            logger.info("Device: CPU")

    return device


def device_label(device: torch.device) -> str:
    """Human-readable device name for logging."""
    if device.type == "cuda":
        name = torch.cuda.get_device_name(device)
        return f"cuda ({name})"
    if device.type == "mps":
        return "mps (Apple Metal)"
    return "cpu"


def should_pin_memory(device: torch.device) -> bool:
    """Pin memory only for CUDA — not supported / useful for MPS or CPU."""
    return device.type == "cuda"


def load_config(path: str = "config.yaml") -> dict[str, Any]:
    """
    Load YAML configuration from disk.

    Args:
        path: Path to config file (relative to project root or absolute).

    Returns:
        Parsed configuration dictionary.
    """
    config_path = resolve_path(path)
    with config_path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    category = config.get("data", {}).get("category", "")
    if category != PRODUCT_CATEGORY:
        raise ValueError(
            f"This project is configured for MVTec AD '{PRODUCT_CATEGORY}' only "
            f"(config.data.category is '{category}')."
        )
    return config


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    loss: float,
    path: str | Path,
    extra: dict[str, Any] | None = None,
) -> None:
    """Persist model, optimizer, and training metadata (atomic write)."""
    save_path = Path(path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = save_path.with_suffix(save_path.suffix + ".tmp")

    payload: dict[str, Any] = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "loss": loss,
    }
    if extra:
        payload.update(extra)
    torch.save(payload, tmp_path)
    os.replace(tmp_path, save_path)


def _is_valid_checkpoint(path: Path) -> bool:
    """Return True if a checkpoint file can be loaded."""
    if not path.exists() or path.stat().st_size < 1024:
        return False
    try:
        torch.load(path, map_location="cpu", weights_only=False)
        return True
    except Exception:
        return False


def resolve_model_checkpoint(model_path: str | Path) -> Path:
    """
    Resolve a usable model checkpoint, falling back to periodic saves if needed.

    Search order:
        1. Requested path (e.g. models/autoencoder_best.pth)
        2. models/checkpoints/last.pth
        3. Newest models/checkpoints/epoch_*.pth
    """
    primary = resolve_path(model_path)
    candidates = [primary]

    root = get_project_root()
    checkpoint_dir = root / "models" / "checkpoints"
    if checkpoint_dir.exists():
        candidates.append(checkpoint_dir / "last.pth")
        candidates.extend(
            sorted(checkpoint_dir.glob("epoch_*.pth"), reverse=True)
        )

    seen: set[Path] = set()
    unique_candidates = []
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique_candidates.append(resolved)

    for candidate in unique_candidates:
        if _is_valid_checkpoint(candidate):
            if candidate != primary.resolve():
                logger.warning(
                    "Checkpoint %s is missing or corrupted; using %s instead.",
                    primary,
                    candidate,
                )
            return candidate

    raise FileNotFoundError(
        f"No valid checkpoint found near {primary}. "
        "Train the model first, or restore from models/checkpoints/epoch_*.pth."
    )


def load_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[int, float]:
    """
    Restore model (and optionally optimizer) from a checkpoint.

    Returns:
        Tuple of (epoch, loss) stored in the checkpoint.
    """
    load_path = resolve_model_checkpoint(path)
    try:
        checkpoint = torch.load(load_path, map_location="cpu", weights_only=False)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load checkpoint {load_path}. "
            "The file may be corrupted (often caused by stopping training mid-save). "
            "Try copying a valid file from models/checkpoints/epoch_*.pth to "
            "models/autoencoder_best.pth."
        ) from exc

    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    return int(checkpoint.get("epoch", 0)), float(checkpoint.get("loss", 0.0))


def plot_training_curves(
    train_losses: list[float],
    val_losses: list[float],
    save_path: str | Path,
) -> None:
    """Plot and save train/validation loss curves."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(10, 6))
    epochs = range(1, len(train_losses) + 1)
    plt.plot(epochs, train_losses, label="Train Loss", linewidth=2)
    plt.plot(epochs, val_losses, label="Val Loss", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.title("Training & Validation Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    save_path: str | Path,
) -> None:
    """Plot and save a confusion matrix heatmap."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Good", "Defect"],
    )
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_roc_curve(
    y_true: np.ndarray,
    scores: np.ndarray,
    save_path: str | Path,
) -> None:
    """Plot ROC curve and save to disk."""
    from sklearn.metrics import auc, roc_curve

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fpr, tpr, _ = roc_curve(y_true, scores)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.4f}", linewidth=2)
    plt.plot([0, 1], [0, 1], "k--", alpha=0.5)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve — DefectVision")
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def compute_reconstruction_error(
    original: torch.Tensor | np.ndarray,
    reconstructed: torch.Tensor | np.ndarray,
    method: str = "mean",
    topk_percent: float = 5.0,
) -> float:
    """
    Scalar anomaly score from per-pixel absolute reconstruction error.

    Args:
        original: Input tensor/array (C, H, W) or (B, C, H, W).
        reconstructed: Reconstructed tensor/array, same shape as original.
        method: ``mean`` | ``max`` | ``topk`` (mean of worst pixel percent).
        topk_percent: Percent of highest-error pixels for ``topk`` method.

    Returns:
        Scalar score in [0, 1] for normalized inputs.
    """
    if isinstance(original, torch.Tensor):
        original = original.detach().cpu().numpy()
    if isinstance(reconstructed, torch.Tensor):
        reconstructed = reconstructed.detach().cpu().numpy()

    if original.ndim == 4:
        original = original[0]
        reconstructed = reconstructed[0]

    err = np.abs(original - reconstructed)
    if err.ndim == 3:
        err_map = np.mean(err, axis=0)
    else:
        err_map = err

    method = method.lower()
    if method == "max":
        return float(np.max(err_map))
    if method == "topk":
        flat = np.sort(err_map.ravel())
        k = max(1, int(len(flat) * topk_percent / 100.0))
        return float(flat[-k:].mean())
    return float(np.mean(err_map))


def get_score_settings(config: dict[str, Any]) -> dict[str, Any]:
    """Read anomaly score method settings from config."""
    eval_cfg = config.get("evaluation", {})
    return {
        "method": eval_cfg.get("score_method", "topk"),
        "topk_percent": float(eval_cfg.get("topk_percent", 5.0)),
    }


def generate_heatmap(
    original: torch.Tensor | np.ndarray,
    reconstructed: torch.Tensor | np.ndarray,
    colormap: int = cv2.COLORMAP_JET,
) -> np.ndarray:
    """
    Build a color heatmap from per-pixel absolute reconstruction error.

    Args:
        original: Original image (C, H, W) or (H, W, C) numpy / tensor.
        reconstructed: Reconstructed image, same layout.
        colormap: OpenCV colormap constant.

    Returns:
        RGB heatmap as uint8 array (H, W, 3).
    """
    if isinstance(original, torch.Tensor):
        original = original.detach().cpu().numpy()
    if isinstance(reconstructed, torch.Tensor):
        reconstructed = reconstructed.detach().cpu().numpy()

    # Normalize to (H, W, C) for spatial error map
    if original.ndim == 3 and original.shape[0] in (1, 3):
        original = np.transpose(original, (1, 2, 0))
    if reconstructed.ndim == 3 and reconstructed.shape[0] in (1, 3):
        reconstructed = np.transpose(reconstructed, (1, 2, 0))

    error_map = np.mean(np.abs(original - reconstructed), axis=-1)
    error_norm = error_map / (error_map.max() + 1e-8)
    error_uint8 = (error_norm * 255).astype(np.uint8)
    heatmap_bgr = cv2.applyColorMap(error_uint8, colormap)
    return cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)


def overlay_heatmap(
    original: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.45,
) -> np.ndarray:
    """Blend original RGB image with error heatmap for visualization."""
    if original.max() <= 1.0:
        original = (original * 255).astype(np.uint8)
    if original.ndim == 3 and original.shape[0] in (1, 3):
        original = np.transpose(original, (1, 2, 0))
    blended = cv2.addWeighted(original.astype(np.uint8), 1 - alpha, heatmap, alpha, 0)
    return blended


def save_threshold_json(
    threshold: float,
    path: str = "models/threshold.json",
    meta: dict[str, Any] | None = None,
) -> Path:
    """Persist the active anomaly threshold for app/predict inference."""
    import json

    save_path = resolve_path(path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {"threshold": threshold}
    if meta:
        payload.update(meta)
    save_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return save_path


def load_threshold_json(path: str = "models/threshold.json") -> float | None:
    """Load saved anomaly threshold if available."""
    data = load_threshold_metadata(path)
    if data is None:
        return None
    return float(data["threshold"])


def load_threshold_metadata(path: str = "models/threshold.json") -> dict[str, Any] | None:
    """Load threshold file including architecture / score settings metadata."""
    import json

    p = resolve_path(path)
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def threshold_metadata_matches(
    meta: dict[str, Any] | None,
    config: dict[str, Any],
    model_path: str | Path,
) -> bool:
    """True if saved threshold was computed for the same model and score settings."""
    if not meta:
        return False
    from src.model import get_model_architecture, get_model_checkpoint_path

    expected_arch = get_model_architecture(config)
    saved_arch = str(meta.get("architecture", "")).lower()
    if saved_arch and saved_arch != expected_arch:
        return False

    expected_path = str(resolve_path(get_model_checkpoint_path(config)))
    saved_path = meta.get("model_path")
    if saved_path and str(resolve_path(saved_path)) != expected_path:
        return False

    score = get_score_settings(config)
    if meta.get("score_method") and meta["score_method"] != score["method"]:
        return False
    if "topk_percent" in meta and float(meta["topk_percent"]) != score["topk_percent"]:
        return False
    return True


def parse_threshold_setting(value: Any) -> float | str | None:
    """Parse threshold from config (numeric, auto, balanced, or None)."""
    if value is None:
        return "auto"
    if isinstance(value, str):
        lowered = value.lower()
        if lowered in {"auto", "balanced"}:
            return lowered
    return float(value)


def find_balanced_threshold(
    y_true: np.ndarray,
    scores: np.ndarray,
    target_total_errors: int = 7,
) -> tuple[float, dict[str, int]]:
    """
    Golden-middle threshold: minimize total errors, target <= ``target_total_errors``.

    Tie-breakers (in order):
        1. Total errors <= target (if any threshold achieves it)
        2. Lowest total errors (FP + FN)
        3. Most balanced split |FP - FN|

    Returns:
        (threshold, dict with fp, fn, total_errors, target_met)
    """
    candidates: list[tuple[tuple, float, int, int]] = []

    for threshold in np.linspace(float(scores.min()), float(scores.max()), 500):
        preds = (scores >= threshold).astype(int)
        fp = int(np.sum((preds == 1) & (y_true == 0)))
        fn = int(np.sum((preds == 0) & (y_true == 1)))
        total = fp + fn
        within_target = total <= target_total_errors
        balance = abs(fp - fn)
        sort_key = (0 if within_target else 1, total, balance)
        candidates.append((sort_key, float(threshold), fp, fn))

    candidates.sort(key=lambda x: x[0])
    _, best_t, fp, fn = candidates[0]
    total = fp + fn
    return best_t, {
        "fp": fp,
        "fn": fn,
        "total_errors": total,
        "target_met": total <= target_total_errors,
        "target_total_errors": target_total_errors,
    }


def find_optimal_threshold(
    y_true: np.ndarray,
    scores: np.ndarray,
) -> float:
    """
    Search thresholds on validation scores to maximize F1.

    Args:
        y_true: Binary ground-truth labels.
        scores: Reconstruction error scores (higher = more anomalous).

    Returns:
        Threshold value that maximizes F1 on the provided data.
    """
    from sklearn.metrics import f1_score

    candidates = np.linspace(scores.min(), scores.max(), 200)
    best_threshold = candidates[0]
    best_f1 = -1.0

    for threshold in candidates:
        preds = (scores >= threshold).astype(int)
        f1 = f1_score(y_true, preds, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = float(threshold)

    return best_threshold


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    scores: np.ndarray,
) -> dict[str, float]:
    """Compute standard binary classification metrics."""
    from sklearn.metrics import (
        accuracy_score,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    try:
        metrics["auc_roc"] = float(roc_auc_score(y_true, scores))
    except ValueError:
        metrics["auc_roc"] = float("nan")
    return metrics


def load_best_val_loss(path: str | Path) -> float:
    """Read best validation loss from a checkpoint without loading weights."""
    load_path = resolve_model_checkpoint(path)
    checkpoint = torch.load(load_path, map_location="cpu", weights_only=False)
    return float(checkpoint.get("loss", float("inf")))


def plot_score_distribution(
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    save_path: str | Path,
) -> None:
    """Histogram of reconstruction scores for good vs defect."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    good = scores[labels == 0]
    defect = scores[labels == 1]

    plt.figure(figsize=(10, 6))
    bins = 30
    plt.hist(good, bins=bins, alpha=0.65, label=f"Good (n={len(good)})", color="#21c354")
    plt.hist(defect, bins=bins, alpha=0.65, label=f"Defect (n={len(defect)})", color="#ff4b4b")
    plt.axvline(threshold, color="black", linestyle="--", linewidth=2, label=f"Threshold {threshold:.4f}")
    plt.xlabel("Reconstruction error")
    plt.ylabel("Count")
    plt.title("Score Distribution — Cable")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_per_defect_recall(
    per_defect: dict[str, dict[str, float]],
    save_path: str | Path,
) -> None:
    """Bar chart of recall per cable defect type."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    names = sorted(per_defect.keys())
    recalls = [per_defect[n]["recall"] for n in names]

    plt.figure(figsize=(10, 5))
    bars = plt.bar(names, recalls, color="#4472C4")
    plt.axhline(0.9, color="gray", linestyle=":", alpha=0.7, label="90% recall")
    plt.ylim(0, 1.05)
    plt.ylabel("Recall")
    plt.title("Defect Detection Recall by Type — Cable")
    plt.xticks(rotation=35, ha="right")
    for bar, val in zip(bars, recalls):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02, f"{val:.0%}", ha="center", fontsize=9)
    plt.legend()
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def compute_per_defect_metrics(
    defect_types: list[str],
    labels: np.ndarray,
    predictions: np.ndarray,
    scores: np.ndarray,
) -> dict[str, dict[str, float]]:
    """Per defect-type detection stats (good bucket + each defect folder)."""
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

    result: dict[str, dict[str, float]] = {}
    unique_types = sorted(set(defect_types))

    for dtype in unique_types:
        mask = np.array([t == dtype for t in defect_types])
        y_true = labels[mask]
        y_pred = predictions[mask]
        y_scores = scores[mask]
        entry: dict[str, float] = {
            "count": float(mask.sum()),
            "accuracy": float(accuracy_score(y_true, y_pred)),
        }
        if dtype == "good":
            entry["false_positive_rate"] = float((y_pred == 1).mean())
        else:
            entry["recall"] = float(recall_score(y_true, y_pred, zero_division=0))
            entry["precision"] = float(precision_score(y_true, y_pred, zero_division=0))
            entry["f1"] = float(f1_score(y_true, y_pred, zero_division=0))
            entry["mean_score"] = float(y_scores.mean())
        result[dtype] = entry
    return result


def write_evaluation_report(
    metrics: dict[str, float],
    threshold: float,
    baseline_metrics: dict[str, float] | None,
    save_path: str | Path,
    threshold_source: str = "config",
    good_misclassified: int | None = None,
    good_total: int | None = None,
    per_defect: dict[str, dict[str, float]] | None = None,
    alt_metrics: dict[str, float] | None = None,
    alt_threshold: float | None = None,
    alt_threshold_source: str | None = None,
) -> None:
    """Write evaluation summary markdown report."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "# DefectVision Evaluation Summary — Cable",
        "",
        "Automated report generated by `scripts/evaluate.py`.",
        "",
        "## Metrics (Autoencoder)",
        "",
        "| Metric | Value |",
        "|--------|-------|",
        f"| Accuracy | {metrics['accuracy']:.4f} |",
        f"| Precision | {metrics['precision']:.4f} |",
        f"| Recall | {metrics['recall']:.4f} |",
        f"| F1 Score | {metrics['f1']:.4f} |",
        f"| AUC-ROC | {metrics['auc_roc']:.4f} |",
        "",
        "## Threshold (production)",
        "",
        f"Reconstruction error threshold: **{threshold:.6f}**",
        f"Source: `{threshold_source}`",
        "",
    ]

    if good_misclassified is not None and good_total is not None:
        lines.extend(
            [
                f"Good images flagged as DEFECT: **{good_misclassified}/{good_total}**",
                "",
            ]
        )

    if alt_metrics and alt_threshold is not None:
        lines.extend(
            [
                "## Alternative Threshold (analysis)",
                "",
                f"Threshold: **{alt_threshold:.6f}** — `{alt_threshold_source}`",
                "",
                "| Metric | Value |",
                "|--------|-------|",
                f"| Accuracy | {alt_metrics['accuracy']:.4f} |",
                f"| F1 Score | {alt_metrics['f1']:.4f} |",
                f"| AUC-ROC | {alt_metrics['auc_roc']:.4f} |",
                "",
            ]
        )

    if per_defect:
        lines.extend(
            [
                "## Per Defect Type",
                "",
                "| Type | Count | Recall | Mean error |",
                "|------|-------|--------|------------|",
            ]
        )
        for dtype in sorted(per_defect.keys()):
            row = per_defect[dtype]
            count = int(row["count"])
            if dtype == "good":
                fpr = row.get("false_positive_rate", 0.0)
                lines.append(f"| good | {count} | — | FPR {fpr:.1%} |")
            else:
                recall = row.get("recall", 0.0)
                mean_sc = row.get("mean_score", 0.0)
                lines.append(f"| {dtype} | {count} | {recall:.1%} | {mean_sc:.4f} |")
        lines.append("")

    if baseline_metrics:
        lines.extend(
            [
                "## Baseline Comparison (Pixel Statistics)",
                "",
                "| Metric | Autoencoder | Baseline |",
                "|--------|-------------|----------|",
                f"| Accuracy | {metrics['accuracy']:.4f} | {baseline_metrics['accuracy']:.4f} |",
                f"| Precision | {metrics['precision']:.4f} | {baseline_metrics['precision']:.4f} |",
                f"| Recall | {metrics['recall']:.4f} | {baseline_metrics['recall']:.4f} |",
                f"| F1 Score | {metrics['f1']:.4f} | {baseline_metrics['f1']:.4f} |",
                f"| AUC-ROC | {metrics['auc_roc']:.4f} | {baseline_metrics['auc_roc']:.4f} |",
                "",
            ]
        )

    save_path.write_text("\n".join(lines), encoding="utf-8")
