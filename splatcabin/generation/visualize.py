"""Visualization utilities for generated synthetic data."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from splatcabin.utils.io import load_image, load_json


def draw_bbox(image: np.ndarray, bbox: dict, color: tuple = (0, 255, 0)) -> np.ndarray:
    """Draw bounding box on image."""
    if not bbox:
        return image
    img = image.copy()
    x, y, w, h = bbox["x"], bbox["y"], bbox["w"], bbox["h"]
    cv2.rectangle(img, (x, y), (x + w, y + h), color, 2)
    return img


def draw_keypoints(
    image: np.ndarray,
    keypoints: list[dict],
    radius: int = 4,
    color: tuple = (255, 0, 0),
) -> np.ndarray:
    """Draw keypoints on image."""
    img = image.copy()
    for kp in keypoints:
        if kp.get("visible", True):
            x, y = int(kp["x"]), int(kp["y"])
            cv2.circle(img, (x, y), radius, color, -1)
            cv2.putText(img, kp["name"][:3], (x + 5, y - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.3, color, 1)
    return img


def draw_annotation(
    image: np.ndarray,
    annotation: dict,
    show_bbox: bool = True,
    show_keypoints: bool = True,
    show_label: bool = True,
) -> np.ndarray:
    """Draw full annotation overlay on an image."""
    img = image.copy()

    if show_bbox and "bbox" in annotation and annotation["bbox"]:
        img = draw_bbox(img, annotation["bbox"])

    if show_keypoints and "keypoints" in annotation:
        img = draw_keypoints(img, annotation["keypoints"])

    if show_label:
        label = f"{annotation.get('action_name', '?')} ({annotation.get('pose_name', '?')})"
        cv2.putText(img, label, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    return img


def visualize_dataset_samples(
    dataset_dir: str | Path,
    split: str = "train",
    num_samples: int = 16,
    save_path: Optional[str | Path] = None,
) -> np.ndarray:
    """Create a grid visualization of dataset samples with annotations."""
    from splatcabin.utils.visualization import create_comparison_grid

    dataset_dir = Path(dataset_dir)
    annotations = load_json(dataset_dir / f"{split}.json")

    images = []
    titles = []
    for ann in annotations[:num_samples]:
        img_path = dataset_dir / ann["image_path"]
        if img_path.exists():
            img = load_image(img_path)
            img = draw_annotation(img, ann)
            images.append(img)
            titles.append(ann.get("action_name", "unknown"))

    if images:
        fig = create_comparison_grid(images, titles, ncols=4, save_path=save_path)
        return fig
    return None
