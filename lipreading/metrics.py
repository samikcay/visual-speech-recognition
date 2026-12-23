"""Classification metrics, per-class tables, confusion matrix, and training plots."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    id_to_label: dict[int, str],
    y_Top3: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute accuracy, macro/weighted F1, per-class precision/recall/F1, and confusion matrix."""
    true_arr = np.asarray(y_true, dtype=np.int64)
    pred_arr = np.asarray(y_pred, dtype=np.int64)
    if true_arr.shape != pred_arr.shape:
        raise ValueError(f"Shape mismatch: y_true {true_arr.shape} vs y_pred {pred_arr.shape}")
    if true_arr.size == 0:
        raise ValueError("Cannot compute metrics on empty predictions")

    num_classes = len(id_to_label)
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (true_arr, pred_arr), 1)

    tp = np.diag(cm).astype(np.float64)
    support = cm.sum(axis=1).astype(np.float64)
    predicted_count = cm.sum(axis=0).astype(np.float64)

    precision = np.divide(tp, predicted_count, out=np.zeros_like(tp), where=predicted_count > 0)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    denom = precision + recall
    f1 = np.divide(2.0 * precision * recall, denom, out=np.zeros_like(tp), where=denom > 0)

    present_mask = support > 0
    macro_precision = float(precision[present_mask].mean()) if present_mask.any() else 0.0
    macro_recall = float(recall[present_mask].mean()) if present_mask.any() else 0.0
    macro_f1 = float(f1[present_mask].mean()) if present_mask.any() else 0.0
    weighted_f1 = float(np.sum(f1 * support) / np.sum(support)) if support.sum() > 0 else 0.0
    accuracy = float((true_arr == pred_arr).mean())

    top3_accuracy = None
    if y_Top3 is not None:
        top3_arr = np.asarray(y_Top3, dtype=np.int64)
        hits = (top3_arr == true_arr[:, np.newaxis]).any(axis=1)
        top3_accuracy = float(hits.mean())

    per_class = []
    for class_id in range(num_classes):
        per_class.append(
            {
                "label_id": class_id,
                "label": id_to_label[class_id],
                "support": int(support[class_id]),
                "precision": round(float(precision[class_id]), 4),
                "recall": round(float(recall[class_id]), 4),
                "f1": round(float(f1[class_id]), 4),
            }
        )

    result: dict[str, Any] = {
        "num_samples": int(true_arr.size),
        "accuracy": round(accuracy, 4),
        "macro_precision": round(macro_precision, 4),
        "macro_recall": round(macro_recall, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }
    if top3_accuracy is not None:
        result["top3_accuracy"] = round(top3_accuracy, 4)
    return result


def save_per_class_csv(per_class: list[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["label_id", "label", "support", "precision", "recall", "f1"],
        )
        writer.writeheader()
        writer.writerows(per_class)


def save_confusion_matrix_plot(
    confusion_matrix: list[list[int]] | np.ndarray,
    labels: list[str],
    output_path: Path,
    title: str = "Confusion Matrix",
    normalize: bool = True,
) -> None:
    """Render and save a labeled 26x26 confusion matrix PNG."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm = np.asarray(confusion_matrix, dtype=np.float64)
    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)
        display = np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums > 0)
    else:
        display = cm

    fig, ax = plt.subplots(figsize=(11, 9.5), dpi=160)
    im = ax.imshow(display, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0 if normalize else None)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ticks = np.arange(len(labels))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Predicted Word", fontsize=10)
    ax.set_ylabel("True Word", fontsize=10)
    ax.set_title(title, fontsize=12, pad=10)

    threshold = float(display.max()) * 0.55 if display.size else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = display[i, j]
            if (normalize and val >= 0.05) or (not normalize and val > 0):
                txt = f"{val:.2f}" if normalize else f"{int(val)}"
                ax.text(
                    j,
                    i,
                    txt,
                    ha="center",
                    va="center",
                    fontsize=6.5,
                    color="white" if val > threshold else "#1f2937",
                )

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)


def save_training_curves_plot(history: list[dict[str, Any]], output_path: Path, title: str = "") -> None:
    """Plot train/val loss and validation accuracy/macro-F1 curves over epochs."""
    if not history:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [int(row["epoch"]) for row in history]
    train_loss = [float(row["train_loss"]) for row in history]
    val_loss = [float(row["val_loss"]) for row in history]
    val_acc = [float(row["val_accuracy"]) for row in history]
    val_f1 = [float(row["val_macro_f1"]) for row in history]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5), dpi=160)
    ax1.plot(epochs, train_loss, marker="o", markersize=3.5, label="Train Loss")
    ax1.plot(epochs, val_loss, marker="s", markersize=3.5, label="Val Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.set_title("Optimization Loss")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.plot(epochs, val_acc, marker="o", markersize=3.5, label="Val Accuracy")
    ax2.plot(epochs, val_f1, marker="s", markersize=3.5, label="Val Macro F1")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Score")
    ax2.set_ylim(0.0, 1.02)
    ax2.set_title("Validation Performance")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    if title:
        fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)
