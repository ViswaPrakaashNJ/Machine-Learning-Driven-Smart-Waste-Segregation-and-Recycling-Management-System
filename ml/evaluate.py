"""Evaluate a trained waste classifier and emit metrics plus confusion matrix."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import yaml

logger = logging.getLogger(__name__)
DEFAULT_CONFIG_PATH = Path("config/settings.yaml")


def load_config(config_path: Path) -> dict[str, Any]:
    """Load YAML configuration from disk."""
    with config_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Configuration at {config_path} must be a YAML mapping.")
    return data


def compute_classification_metrics(
    y_true: list[str],
    y_pred: list[str],
    confidences: list[float],
    classes: list[str],
    threshold: float,
) -> dict[str, Any]:
    """Compute real accuracy, precision/recall/F1, confusion matrix, and reject-threshold stats."""
    if not y_true:
        raise ValueError("Cannot compute metrics on an empty evaluation set.")

    class_to_idx = {name: i for i, name in enumerate(classes)}
    matrix = np.zeros((len(classes), len(classes)), dtype=int)
    for truth, pred in zip(y_true, y_pred, strict=True):
        if truth in class_to_idx and pred in class_to_idx:
            matrix[class_to_idx[truth], class_to_idx[pred]] += 1

    total = len(y_true)
    correct = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == p)
    accuracy = correct / total

    per_class: dict[str, dict[str, float | int]] = {}
    supports: list[int] = []
    precisions: list[float] = []
    recalls: list[float] = []
    f1s: list[float] = []

    for i, name in enumerate(classes):
        tp = int(matrix[i, i])
        fp = int(matrix[:, i].sum() - tp)
        fn = int(matrix[i, :].sum() - tp)
        support = int(matrix[i, :].sum())
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        per_class[name] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": support,
        }
        supports.append(support)
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)

    active_indices = [i for i, s in enumerate(supports) if s > 0]
    macro_precision = (
        float(np.mean([precisions[i] for i in active_indices])) if active_indices else 0.0
    )
    macro_recall = float(np.mean([recalls[i] for i in active_indices])) if active_indices else 0.0
    macro_f1 = float(np.mean([f1s[i] for i in active_indices])) if active_indices else 0.0

    total_support = sum(supports) or 1
    weighted_f1 = sum(f * s for f, s in zip(f1s, supports, strict=True)) / total_support

    accepted = [
        (t, p)
        for t, p, c in zip(y_true, y_pred, confidences, strict=True)
        if c >= threshold
    ]
    coverage = len(accepted) / total
    accepted_accuracy = (
        sum(1 for t, p in accepted if t == p) / len(accepted) if accepted else 0.0
    )

    return {
        "samples": total,
        "top1_accuracy": round(accuracy, 4),
        "macro_precision": round(macro_precision, 4),
        "macro_recall": round(macro_recall, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "mean_confidence": round(float(np.mean(confidences)), 4),
        "threshold": threshold,
        "accepted_coverage": round(coverage, 4),
        "reject_rate": round(1.0 - coverage, 4),
        "accepted_accuracy": round(accepted_accuracy, 4),
        "per_class": per_class,
        "classes": classes,
        "confusion_matrix": matrix.tolist(),
    }


def save_confusion_matrix_plot(
    matrix: np.ndarray,
    classes: list[str],
    output_path: Path,
    title: str,
) -> None:
    """Save a labeled confusion matrix PNG using matplotlib."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(matrix, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(len(classes)),
        yticks=np.arange(len(classes)),
        xticklabels=classes,
        yticklabels=classes,
        ylabel="True class",
        xlabel="Predicted class",
        title=title,
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    vmax = matrix.max() if matrix.size else 0
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = int(matrix[i, j])
            ax.text(
                j,
                i,
                str(value),
                ha="center",
                va="center",
                color="white" if vmax and value > vmax / 2 else "black",
            )

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def evaluate_model(
    config: dict[str, Any],
    weights_path: Path,
    split: str = "test",
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Run inference over the requested split and persist evaluation artifacts."""
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError(
            "Ultralytics is not installed. Run `pip install -r requirements.txt`."
        ) from exc

    if split not in ("val", "test"):
        raise ValueError("Evaluation split must be 'val' or 'test'.")

    if not weights_path.exists():
        raise FileNotFoundError(f"Model weights not found at {weights_path}")

    classes = list(config["classes"])
    allowed = {ext.lower() for ext in config["ml"]["allowed_extensions"]}
    threshold = float(config["decision"]["confidence_threshold"])
    split_dir = Path(config["paths"]["processed_data_dir"]) / split
    out_dir = output_dir or Path(config["paths"]["eval_output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    image_items: list[tuple[Path, str]] = []
    for class_name in classes:
        class_dir = split_dir / class_name
        if not class_dir.exists():
            continue
        for img_path in sorted(class_dir.iterdir()):
            if img_path.is_file() and img_path.suffix.lower() in allowed:
                image_items.append((img_path, class_name))

    if not image_items:
        raise FileNotFoundError(f"No evaluation images found in {split_dir}")

    model = YOLO(str(weights_path))
    model_names: dict[int, str] = model.names

    y_true: list[str] = []
    y_pred: list[str] = []
    confidences: list[float] = []

    for img_path, true_label in image_items:
        preds = model.predict(
            source=str(img_path),
            imgsz=int(config["ml"]["image_size"]),
            verbose=False,
        )
        probs = preds[0].probs
        top_idx = int(probs.top1)
        top_conf = float(probs.top1conf)
        pred_label = model_names.get(top_idx, "other")

        y_true.append(true_label)
        y_pred.append(pred_label)
        confidences.append(top_conf)

    metrics = compute_classification_metrics(
        y_true=y_true,
        y_pred=y_pred,
        confidences=confidences,
        classes=classes,
        threshold=threshold,
    )
    metrics["split"] = split
    metrics["weights_path"] = str(weights_path)

    metrics_path = out_dir / f"metrics_{split}.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    cm_path = out_dir / f"confusion_matrix_{split}.png"
    save_confusion_matrix_plot(
        np.asarray(metrics["confusion_matrix"], dtype=int),
        classes=classes,
        output_path=cm_path,
        title=f"Waste Classifier Confusion Matrix ({split})",
    )

    logger.info(
        "Eval (%s): samples=%d top1=%.4f macro_f1=%.4f accepted_acc=%.4f reject_rate=%.4f",
        split,
        metrics["samples"],
        metrics["top1_accuracy"],
        metrics["macro_f1"],
        metrics["accepted_accuracy"],
        metrics["reject_rate"],
    )
    logger.info("Saved metrics to %s and confusion matrix to %s", metrics_path, cm_path)
    return metrics


def main() -> None:
    """CLI entry point for model evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate trained YOLO waste classifier.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--weights", type=Path, default=None)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    logging.basicConfig(
        level=cfg.get("logging", {}).get("level", "INFO"),
        format=cfg.get("logging", {}).get("format", "%(levelname)s | %(message)s"),
    )

    default_weights = Path(cfg["paths"]["runs_dir"]) / "waste_cls" / "weights" / "best.pt"
    weights_path = args.weights or default_weights
    evaluate_model(cfg, weights_path=weights_path, split=args.split, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
