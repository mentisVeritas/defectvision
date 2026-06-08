"""Rich terminal output for evaluation results."""

from __future__ import annotations

from typing import Any


def print_evaluation_summary(
    results: dict[str, Any],
    config: dict[str, Any],
) -> None:
    """Structured evaluation report for the terminal."""
    metrics = results["metrics"]
    eval_cfg = config.get("evaluation", {})

    print("\n" + "=" * 56)
    print("  DefectVision Evaluation — Cable")
    print("=" * 56)

    print(f"\n  Threshold: {results['threshold']:.6f}")
    print(f"  Source:    {results['threshold_source']}")

    if results.get("alt_threshold") is not None:
        alt_m = results["alt_metrics"]
        print(f"\n  Alt threshold: {results['alt_threshold']:.6f} ({results['alt_threshold_source']})")
        print(f"  Alt F1: {alt_m['f1']:.4f}  Accuracy: {alt_m['accuracy']:.4f}")

    print("\n  --- Test metrics ---")
    print(f"  Accuracy:  {metrics['accuracy']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")
    print(f"  F1:        {metrics['f1']:.4f}")
    print(f"  AUC-ROC:   {metrics['auc_roc']:.4f}")

    good_fp = int(((results["predictions"] == 1) & (results["labels"] == 0)).sum())
    good_total = int((results["labels"] == 0).sum())
    fn = int(((results["predictions"] == 0) & (results["labels"] == 1)).sum())
    print(f"\n  False positives (good→defect): {good_fp}/{good_total}")
    print(f"  False negatives (missed defect): {fn}")

    per_defect = results.get("per_defect")
    if per_defect:
        print("\n  --- Per defect type (recall) ---")
        for dtype in sorted(per_defect.keys()):
            if dtype == "good":
                fpr = per_defect[dtype].get("false_positive_rate", 0.0)
                print(f"  good: FPR {fpr:.1%} ({int(per_defect[dtype]['count'])} images)")
            else:
                rec = per_defect[dtype].get("recall", 0.0)
                n = int(per_defect[dtype]["count"])
                print(f"  {dtype}: recall {rec:.1%} (n={n})")

    if "balanced" in results["threshold_source"]:
        meta = results.get("threshold_meta")
        if meta and not meta.get("target_met"):
            target = meta.get("target_total_errors", eval_cfg.get("max_total_errors", 7))
            print(
                f"\n  ⚠ Balanced target (<={target} errors) not reached: "
                f"best {meta['total_errors']} (fp={meta['fp']}, fn={meta['fn']})"
            )
            print("    Train longer or tune evaluation.topk_percent in config.yaml")

    baseline = results.get("baseline_metrics")
    if baseline:
        print("\n  --- vs pixel baseline ---")
        print(f"  AE AUC {metrics['auc_roc']:.4f}  |  Baseline AUC {baseline['auc_roc']:.4f}")

    print("\n  Saved:")
    print("    models/threshold.json")
    print("    reports/summary.md")
    print("    assets/results/ (ROC, confusion matrix, score distribution, errors/)")
    print("=" * 56 + "\n")
