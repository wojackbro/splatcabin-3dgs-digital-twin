"""Image transforms for SplatCabin synthetic data pipeline."""

from __future__ import annotations

import numpy as np
import torch
from torchvision import transforms as T


def get_train_transforms(input_size: int = 224) -> T.Compose:
    """Standard training augmentations for DMS classifier."""
    return T.Compose([
        T.Resize((input_size, input_size)),
        T.RandomHorizontalFlip(p=0.5),
        T.ColorJitter(brightness=0.3, contrast=0.2, saturation=0.2, hue=0.05),
        T.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.9, 1.1)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def get_eval_transforms(input_size: int = 224) -> T.Compose:
    """Evaluation transforms (deterministic)."""
    return T.Compose([
        T.Resize((input_size, input_size)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def simulate_ir(image: np.ndarray, intensity: float = 0.8) -> np.ndarray:
    """Simulate near-infrared appearance from RGB image.

    Approximation: weighted grayscale emphasizing red channel (NIR
    cameras are most sensitive to wavelengths near red/IR).
    """
    r, g, b = image[..., 0], image[..., 1], image[..., 2]
    nir = (0.6 * r + 0.3 * g + 0.1 * b).astype(np.float32)
    nir = np.clip(nir * intensity, 0, 255).astype(np.uint8)
    return np.stack([nir, nir, nir], axis=-1)


def normalize_depth(depth: np.ndarray) -> np.ndarray:
    """Normalize depth to [0, 1] range for visualization."""
    valid = depth[depth > 0]
    if len(valid) == 0:
        return np.zeros_like(depth)
    d_min, d_max = valid.min(), valid.max()
    if d_max - d_min < 1e-6:
        return np.zeros_like(depth)
    normalized = (depth - d_min) / (d_max - d_min)
    normalized[depth <= 0] = 0
    return normalized


def depth_to_colormap(depth: np.ndarray) -> np.ndarray:
    """Convert depth map to a turbo colormap visualization (HWC uint8)."""
    import matplotlib.pyplot as plt
    norm = normalize_depth(depth)
    cmap = plt.cm.turbo(norm)[..., :3]
    return (cmap * 255).astype(np.uint8)
