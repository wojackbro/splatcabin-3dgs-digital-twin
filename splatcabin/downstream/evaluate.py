"""Evaluation of DMS classifiers on real-world datasets.

Computes accuracy, F1, confusion matrix, and per-class metrics
for comparing synthetic-trained vs. real-trained models.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    dataset: Dataset,
    device: str = "cuda",
    batch_size: int = 32,
    num_workers: int = 4,
) -> dict:
    """Evaluate a model on a dataset.

    Returns:
        Dict with 'accuracy', 'per_class_accuracy', 'confusion_matrix',
        'f1_macro', 'precision_macro', 'recall_macro', 'predictions', 'labels'.
    """
    model.eval()
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )

    all_preds = []
    all_labels = []

    for batch in tqdm(loader, desc="Evaluating"):
        images = batch["image"].to(device)
        labels = batch["label"]

        outputs = model(images)
        _, predicted = outputs.max(1)

        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    accuracy = (all_preds == all_labels).mean() * 100
    num_classes = max(all_labels.max(), all_preds.max()) + 1
    cm = _confusion_matrix(all_labels, all_preds, num_classes)
    per_class = _per_class_metrics(cm)

    precision_macro = np.mean([c["precision"] for c in per_class.values()])
    recall_macro = np.mean([c["recall"] for c in per_class.values()])
    f1_macro = np.mean([c["f1"] for c in per_class.values()])

    return {
        "accuracy": float(accuracy),
        "f1_macro": float(f1_macro),
        "precision_macro": float(precision_macro),
        "recall_macro": float(recall_macro),
        "confusion_matrix": cm,
        "per_class": per_class,
        "predictions": all_preds,
        "labels": all_labels,
    }


def _confusion_matrix(labels: np.ndarray, preds: np.ndarray, num_classes: int) -> np.ndarray:
    """Compute confusion matrix."""
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(labels, preds):
        cm[t, p] += 1
    return cm


def _per_class_metrics(cm: np.ndarray) -> dict:
    """Compute per-class precision, recall, F1 from confusion matrix."""
    num_classes = cm.shape[0]
    results = {}
    for c in range(num_classes):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        results[c] = {
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "support": int(cm[c].sum()),
        }
    return results


def compare_models(
    results: dict[str, dict],
    class_names: Optional[list[str]] = None,
    save_path: Optional[str | Path] = None,
) -> None:
    """Print a comparison table of multiple model evaluation results.

    Args:
        results: Dict mapping model name to evaluate_model() output.
        class_names: Optional list of class names.
        save_path: Optional path to save comparison as JSON.
    """
    print("\n" + "=" * 70)
    print("MODEL COMPARISON")
    print("=" * 70)

    header = f"{'Model':<30} {'Acc':>8} {'F1':>8} {'Prec':>8} {'Rec':>8}"
    print(header)
    print("-" * 70)

    comparison = {}
    for name, res in results.items():
        print(
            f"{name:<30} {res['accuracy']:>7.2f}% {res['f1_macro']:>7.4f} "
            f"{res['precision_macro']:>7.4f} {res['recall_macro']:>7.4f}"
        )
        comparison[name] = {
            "accuracy": res["accuracy"],
            "f1_macro": res["f1_macro"],
            "precision_macro": res["precision_macro"],
            "recall_macro": res["recall_macro"],
        }

    print("=" * 70)

    if save_path:
        import json
        with open(save_path, "w") as f:
            json.dump(comparison, f, indent=2)
        print(f"Comparison saved to {save_path}")
