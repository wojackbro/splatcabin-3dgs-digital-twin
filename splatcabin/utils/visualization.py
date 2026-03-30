"""Visualization utilities for paper-quality figures."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def create_comparison_grid(
    images: list[np.ndarray],
    titles: list[str],
    ncols: int = 4,
    figsize_per_image: tuple[float, float] = (3.5, 3.0),
    save_path: Optional[str | Path] = None,
    dpi: int = 300,
) -> plt.Figure:
    """Create a grid of images with titles for paper figures."""
    n = len(images)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(figsize_per_image[0] * ncols, figsize_per_image[1] * nrows),
    )
    if nrows == 1:
        axes = [axes] if ncols == 1 else list(axes)
    else:
        axes = [ax for row in axes for ax in row]

    for i, (img, title) in enumerate(zip(images, titles)):
        axes[i].imshow(img)
        axes[i].set_title(title, fontsize=10)
        axes[i].axis("off")

    for j in range(n, len(axes)):
        axes[j].axis("off")

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    return fig


def plot_training_curves(
    metrics: dict[str, list[float]],
    xlabel: str = "Epoch",
    save_path: Optional[str | Path] = None,
    dpi: int = 300,
) -> plt.Figure:
    """Plot training/validation curves for paper."""
    fig, axes = plt.subplots(1, len(metrics), figsize=(5 * len(metrics), 4))
    if len(metrics) == 1:
        axes = [axes]

    for ax, (name, values) in zip(axes, metrics.items()):
        ax.plot(values, linewidth=2)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(name)
        ax.set_title(name)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    return fig


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: list[str],
    save_path: Optional[str | Path] = None,
    dpi: int = 300,
) -> plt.Figure:
    """Plot confusion matrix for paper."""
    fig, ax = plt.subplots(figsize=(max(8, len(class_names)), max(6, len(class_names) * 0.8)))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="True label",
        xlabel="Predicted label",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, f"{cm[i, j]:.0f}",
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=8,
            )

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    return fig


def plot_ablation_results(
    x_values: list,
    y_values: dict[str, list[float]],
    xlabel: str = "Number of Samples",
    ylabel: str = "Accuracy (%)",
    save_path: Optional[str | Path] = None,
    dpi: int = 300,
) -> plt.Figure:
    """Plot ablation study results."""
    fig, ax = plt.subplots(figsize=(7, 5))
    markers = ["o", "s", "^", "D", "v"]
    for i, (label, values) in enumerate(y_values.items()):
        ax.plot(x_values, values, marker=markers[i % len(markers)],
                linewidth=2, markersize=8, label=label)

    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    return fig
