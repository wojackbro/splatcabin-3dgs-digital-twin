"""File I/O helpers for SplatCabin."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from PIL import Image


def load_config(path: str | Path = "configs/default.yaml") -> dict[str, Any]:
    """Load YAML configuration file."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path) as f:
        return yaml.safe_load(f)


def save_json(data: dict | list, path: str | Path) -> None:
    """Save data as JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=_json_default)


def load_json(path: str | Path) -> dict | list:
    """Load JSON file."""
    with open(path) as f:
        return json.load(f)


def save_image(image: np.ndarray, path: str | Path) -> None:
    """Save numpy array as image. Expects HWC uint8 or float [0,1]."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if image.dtype == np.float32 or image.dtype == np.float64:
        image = (np.clip(image, 0, 1) * 255).astype(np.uint8)
    Image.fromarray(image).save(path)


def load_image(path: str | Path) -> np.ndarray:
    """Load image as numpy array HWC uint8."""
    return np.array(Image.open(path).convert("RGB"))


def save_depth(depth: np.ndarray, path: str | Path) -> None:
    """Save depth map as 16-bit PNG (millimeters) or .npy."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".npy":
        np.save(path, depth)
    else:
        depth_mm = (depth * 1000).astype(np.uint16)
        Image.fromarray(depth_mm).save(path)


def load_depth(path: str | Path) -> np.ndarray:
    """Load depth map. Returns float32 in meters."""
    path = Path(path)
    if path.suffix == ".npy":
        return np.load(path).astype(np.float32)
    depth_mm = np.array(Image.open(path))
    return depth_mm.astype(np.float32) / 1000.0


def ensure_dir(path: str | Path) -> Path:
    """Create directory if it doesn't exist, return Path."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _json_default(obj: Any) -> Any:
    """JSON serializer for numpy types."""
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")
