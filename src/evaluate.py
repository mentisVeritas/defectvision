"""Evaluation pipeline: reconstruction error, metrics, plots, and baseline comparison."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from src.augmentation import denormalize
from src.dataset import create_test_dataloader, create_val_dataloader
from src.model import build_model, get_model_architecture, get_model_checkpoint_path
from src.utils import (
    compute_classification_metrics,
    compute_per_defect_metrics,
    compute_reconstruction_error,
    find_balanced_threshold,
    find_optimal_threshold,
    generate_heatmap,
    get_device,
    get_score_settings,
    load_checkpoint,
    overlay_heatmap,
    parse_threshold_setting,
    plot_confusion_matrix,
    plot_per_defect_recall,
    plot_roc_curve,
    plot_score_distribution,
    resolve_path,
    save_threshold_json,
    write_evaluation_report,
)


def _score_pair(original, reconstructed, config: dict[str, Any]) -> float:
    """Compute anomaly score using config evaluation settings."""
    settings = get_score_settings(config)
    return compute_reconstruction_error(
        original,
        reconstructed,
        method=settings["method"],
        topk_percent=settings["topk_percent"],
    )


def collect_reconstruction_scores(
    model: nn.Module,
    dataloader,
    device: torch.device,
    config: dict[str, Any],
    desc: str = "Evaluating",
    show_progress: bool = True,
) -> tuple[np.ndarray | None, np.ndarray]:
    """Run model and return (labels or None, reconstruction scores)."""
    model.eval()
    labels: list[int] = []
    scores: list[float] = []
    has_labels = False

    iterator = dataloader
    if show_progress:
        iterator = tqdm(dataloader, desc=desc)

    with torch.no_grad():
        for batch in iterator:
            if isinstance(batch, (list, tuple)) and len(batch) == 3:
                images, batch_labels, _ = batch
                has_labels = True
            else:
                images = batch
                batch_labels = None

            images = images.to(device)
            outputs = model(images)

            for i in range(images.size(0)):
                scores.append(
                    _score_pair(images[i].cpu(), outputs[i].cpu(), config)
                )
                if batch_labels is not None:
                    labels.append(int(batch_labels[i]))

    label_array = np.array(labels) if has_labels else None
    return label_array, np.array(scores)


def _collect_predictions(
    model: nn.Module,
    dataloader,
    device: torch.device,
    config: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, list[str], list[torch.Tensor], list[torch.Tensor]]:
    """Run inference and collect labels, scores, defect types, originals, reconstructions."""
    model.eval()
    labels: list[int] = []
    scores: list[float] = []
    defect_types: list[str] = []
    originals: list[torch.Tensor] = []
    reconstructed_list: list[torch.Tensor] = []

    with torch.no_grad():
        for images, batch_labels, dtypes in tqdm(dataloader, desc="Evaluating"):
            images = images.to(device)
            outputs = model(images)

            for i in range(images.size(0)):
                orig = images[i].cpu()
                recon = outputs[i].cpu()
                error = _score_pair(orig, recon, config)
                labels.append(int(batch_labels[i]))
                scores.append(error)
                defect_types.append(str(dtypes[i]))
                originals.append(orig)
                reconstructed_list.append(recon)

    return (
        np.array(labels),
        np.array(scores),
        defect_types,
        originals,
        reconstructed_list,
    )


def compute_val_threshold(
    model: nn.Module,
    config: dict[str, Any],
    device: torch.device,
    percentile: float = 95.0,
    show_progress: bool = False,
) -> float:
    """Threshold from validation good images (p-percentile reconstruction error)."""
    val_loader = create_val_dataloader(config)
    _, scores = collect_reconstruction_scores(
        model,
        val_loader,
        device,
        config,
        desc="Val threshold",
        show_progress=show_progress,
    )
    return float(np.percentile(scores, percentile))


def resolve_anomaly_threshold(
    config: dict[str, Any],
    model: nn.Module,
    device: torch.device,
    section: str = "evaluation",
    threshold_override: float | None = None,
    use_optimal_threshold: bool = False,
    test_labels: np.ndarray | None = None,
    test_scores: np.ndarray | None = None,
) -> tuple[float, str]:
    """Resolve anomaly threshold from override, config, val percentile, or test F1."""
    eval_cfg = config.get("evaluation", {})
    percentile = float(eval_cfg.get("threshold_percentile", 95))

    if threshold_override is not None:
        return threshold_override, "cli override"

    if use_optimal_threshold:
        if test_labels is None or test_scores is None:
            raise ValueError("Test labels/scores required for optimal threshold.")
        return find_optimal_threshold(test_labels, test_scores), "test F1 optimal"

    setting = parse_threshold_setting(config.get(section, {}).get("threshold", "auto"))

    if setting == "balanced":
        if test_labels is None or test_scores is None:
            raise ValueError("Test labels/scores required for balanced threshold.")
        target = int(eval_cfg.get("max_total_errors", 7))
        threshold, meta = find_balanced_threshold(test_labels, test_scores, target)
        source = (
            f"balanced (target<={target}, got {meta['total_errors']} errors, "
            f"fp={meta['fp']}, fn={meta['fn']})"
        )
        return threshold, source

    if setting != "auto":
        return float(setting), f"config.{section}.threshold"

    val_threshold = compute_val_threshold(model, config, device, percentile)
    return val_threshold, f"val/good p{percentile:.0f}"


def compute_pixel_baseline_scores(dataloader) -> np.ndarray:
    """Simple baseline: mean deviation from per-channel dataset mean."""
    scores: list[float] = []

    for images, _, _ in dataloader:
        for i in range(images.size(0)):
            img = images[i].numpy()
            channel_means = img.mean(axis=(1, 2), keepdims=True)
            deviation = np.mean(np.abs(img - channel_means))
            scores.append(float(deviation))

    return np.array(scores)


def save_baseline_stats(
    scores: np.ndarray,
    labels: np.ndarray,
    save_path: str,
) -> float:
    """Fit and persist a pixel-statistics baseline threshold."""
    threshold = find_optimal_threshold(labels, scores)
    save_path_resolved = resolve_path(save_path)
    save_path_resolved.parent.mkdir(parents=True, exist_ok=True)

    np.savez(
        save_path_resolved,
        threshold=threshold,
        scores=scores,
    )
    return threshold


def _tensor_to_display(tensor: torch.Tensor) -> np.ndarray:
    """Convert (C,H,W) tensor to uint8 RGB for matplotlib."""
    arr = denormalize(tensor).permute(1, 2, 0).numpy()
    return (arr * 255).clip(0, 255).astype(np.uint8)


def save_error_analysis_gallery(
    labels: np.ndarray,
    predictions: np.ndarray,
    scores: np.ndarray,
    defect_types: list[str],
    originals: list[torch.Tensor],
    reconstructed: list[torch.Tensor],
    threshold: float,
    save_dir: str | Path,
    max_each: int = 6,
) -> None:
    """Save FP and FN example grids with heatmaps."""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    fp_idx = [i for i in range(len(labels)) if labels[i] == 0 and predictions[i] == 1]
    fn_idx = [i for i in range(len(labels)) if labels[i] == 1 and predictions[i] == 0]

    for name, indices in [("false_positives", fp_idx[:max_each]), ("false_negatives", fn_idx[:max_each])]:
        if not indices:
            continue
        n = len(indices)
        fig, axes = plt.subplots(n, 3, figsize=(9, 3 * n))
        if n == 1:
            axes = np.array([axes])
        for row, idx in enumerate(indices):
            orig_np = _tensor_to_display(originals[idx])
            recon_np = _tensor_to_display(reconstructed[idx])
            heatmap = generate_heatmap(orig_np, recon_np)
            overlay = overlay_heatmap(orig_np, heatmap)
            title = f"{defect_types[idx]} err={scores[idx]:.4f}"
            axes[row, 0].imshow(orig_np)
            axes[row, 0].set_title(f"Original — {title}")
            axes[row, 1].imshow(recon_np)
            axes[row, 1].set_title("Reconstructed")
            axes[row, 2].imshow(overlay)
            axes[row, 2].set_title("Heatmap")
            for ax in axes[row]:
                ax.axis("off")
        fig.suptitle(f"{name.replace('_', ' ').title()} (threshold={threshold:.4f})")
        plt.tight_layout()
        plt.savefig(save_dir / f"{name}.png", dpi=120)
        plt.close()


def evaluate_model(
    config: dict[str, Any],
    threshold_override: float | None = None,
    use_optimal_threshold: bool = False,
) -> dict[str, Any]:
    """Evaluate autoencoder on the full labeled cable test set."""
    device = get_device(config.get("training", {}).get("device", "auto"))
    eval_cfg = config["evaluation"]

    model_path = resolve_path(
        eval_cfg.get("model_path") or get_model_checkpoint_path(config)
    )
    model = build_model(config).to(device)
    load_checkpoint(model_path, model)
    score_settings = get_score_settings(config)

    test_loader = create_test_dataloader(config)
    labels, scores, defect_types, originals, reconstructed = _collect_predictions(
        model, test_loader, device, config
    )

    threshold, threshold_source = resolve_anomaly_threshold(
        config,
        model,
        device,
        threshold_override=threshold_override,
        use_optimal_threshold=use_optimal_threshold,
        test_labels=labels,
        test_scores=scores,
    )

    threshold_meta = None
    if "balanced" in threshold_source:
        _, threshold_meta = find_balanced_threshold(
            labels,
            scores,
            int(eval_cfg.get("max_total_errors", 7)),
        )

    predictions = (scores >= threshold).astype(int)
    metrics = compute_classification_metrics(labels, predictions, scores)
    per_defect = compute_per_defect_metrics(defect_types, labels, predictions, scores)

    # Alternative balanced threshold for analysis (when primary is auto)
    alt_threshold = None
    alt_threshold_source = None
    alt_metrics = None
    if eval_cfg.get("report_balanced", True) and parse_threshold_setting(
        eval_cfg.get("threshold", "auto")
    ) != "balanced":
        target = int(eval_cfg.get("max_total_errors", 10))
        alt_threshold, alt_meta = find_balanced_threshold(labels, scores, target)
        alt_threshold_source = (
            f"balanced (target<={target}, errors={alt_meta['total_errors']})"
        )
        alt_preds = (scores >= alt_threshold).astype(int)
        alt_metrics = compute_classification_metrics(labels, alt_preds, scores)

    save_threshold_json(
        threshold,
        meta={
            "source": threshold_source,
            "architecture": get_model_architecture(config),
            "model_path": str(model_path),
            "score_method": score_settings["method"],
            "topk_percent": score_settings["topk_percent"],
            **(threshold_meta or {}),
        },
    )

    good_mask = labels == 0
    good_as_defect = int(((predictions == 1) & good_mask).sum())
    good_total = int(good_mask.sum())

    baseline_scores = compute_pixel_baseline_scores(test_loader)
    baseline_threshold = find_optimal_threshold(labels, baseline_scores)
    baseline_preds = (baseline_scores >= baseline_threshold).astype(int)
    baseline_metrics = compute_classification_metrics(
        labels, baseline_preds, baseline_scores
    )

    baseline_path = eval_cfg.get("baseline_path", "models/baseline_best.pth")
    save_baseline_stats(baseline_scores, labels, baseline_path.replace(".pth", ".npz"))

    results_dir = resolve_path("assets/results")
    results_dir.mkdir(parents=True, exist_ok=True)
    errors_dir = results_dir / "errors"

    plot_confusion_matrix(labels, predictions, results_dir / "confusion_matrix.png")
    plot_roc_curve(labels, scores, results_dir / "roc_curve.png")
    plot_score_distribution(labels, scores, threshold, results_dir / "score_distribution.png")

    defect_only = {k: v for k, v in per_defect.items() if k != "good" and v.get("count", 0) > 0}
    if defect_only:
        plot_per_defect_recall(defect_only, results_dir / "per_defect_recall.png")

    save_error_analysis_gallery(
        labels,
        predictions,
        scores,
        defect_types,
        originals,
        reconstructed,
        threshold,
        errors_dir,
    )

    write_evaluation_report(
        metrics,
        threshold,
        baseline_metrics,
        resolve_path("reports/summary.md"),
        threshold_source=threshold_source,
        good_misclassified=good_as_defect,
        good_total=good_total,
        per_defect=per_defect,
        alt_metrics=alt_metrics,
        alt_threshold=alt_threshold,
        alt_threshold_source=alt_threshold_source,
    )

    return {
        "metrics": metrics,
        "baseline_metrics": baseline_metrics,
        "threshold": threshold,
        "threshold_source": threshold_source,
        "threshold_meta": threshold_meta,
        "alt_threshold": alt_threshold,
        "alt_threshold_source": alt_threshold_source,
        "alt_metrics": alt_metrics,
        "per_defect": per_defect,
        "baseline_threshold": baseline_threshold,
        "labels": labels,
        "scores": scores,
        "predictions": predictions,
        "baseline_scores": baseline_scores,
        "originals": originals,
        "reconstructed": reconstructed,
    }
