"""Appearance variation for SMPL-X avatars.

Generates diverse body shapes and vertex colors to simulate different
skin tones and clothing for the synthetic driver monitoring dataset.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch
from torch import Tensor


# Approximate skin tone RGB values (normalized to [0, 1])
SKIN_TONES = {
    "very_light": np.array([0.95, 0.87, 0.80]),
    "light": np.array([0.87, 0.74, 0.63]),
    "medium_light": np.array([0.78, 0.60, 0.45]),
    "medium": np.array([0.65, 0.46, 0.32]),
    "medium_dark": np.array([0.50, 0.33, 0.22]),
    "dark": np.array([0.36, 0.22, 0.14]),
}

# Simple clothing colors for vertex coloring
CLOTHING_COLORS = {
    "white_shirt": np.array([0.9, 0.9, 0.9]),
    "black_shirt": np.array([0.15, 0.15, 0.15]),
    "blue_shirt": np.array([0.2, 0.3, 0.6]),
    "red_shirt": np.array([0.7, 0.15, 0.15]),
    "gray_shirt": np.array([0.5, 0.5, 0.5]),
    "green_shirt": np.array([0.2, 0.5, 0.25]),
    "navy_shirt": np.array([0.1, 0.1, 0.3]),
    "brown_shirt": np.array([0.45, 0.30, 0.18]),
}

# Approximate vertex index ranges for body regions (SMPL-X)
# These are approximate and used for simple per-vertex coloring
BODY_REGION_APPROX = {
    "head": (0, 3000),         # face + head vertices
    "torso": (3000, 6500),     # upper body / clothing
    "arms": (6500, 8500),      # arms
    "hands": (8500, 9500),     # hands
    "legs": (9500, 10475),     # legs
}


class AppearanceSampler:
    """Generates diverse appearance variations for avatars."""

    def __init__(
        self,
        num_betas: int = 10,
        seed: int = 42,
    ):
        self.num_betas = num_betas
        self.rng = np.random.RandomState(seed)

    def sample_body_shape(self) -> Tensor:
        """Sample random body shape parameters."""
        betas = self.rng.randn(1, self.num_betas).astype(np.float32)
        betas *= 1.5  # scale for visible variation
        return torch.from_numpy(betas)

    def sample_skin_tone(self) -> np.ndarray:
        """Sample a random skin tone."""
        tones = list(SKIN_TONES.values())
        idx = self.rng.randint(len(tones))
        variation = self.rng.randn(3) * 0.03
        return np.clip(tones[idx] + variation, 0, 1)

    def sample_clothing_color(self) -> np.ndarray:
        """Sample a random clothing color."""
        colors = list(CLOTHING_COLORS.values())
        idx = self.rng.randint(len(colors))
        variation = self.rng.randn(3) * 0.05
        return np.clip(colors[idx] + variation, 0, 1)

    def create_vertex_colors(
        self,
        num_vertices: int,
        skin_tone: Optional[np.ndarray] = None,
        clothing_color: Optional[np.ndarray] = None,
    ) -> Tensor:
        """Create per-vertex colors combining skin tone and clothing.

        Args:
            num_vertices: Number of mesh vertices.
            skin_tone: RGB skin color (3,).
            clothing_color: RGB clothing color (3,).

        Returns:
            (num_vertices, 3) tensor of vertex colors.
        """
        if skin_tone is None:
            skin_tone = self.sample_skin_tone()
        if clothing_color is None:
            clothing_color = self.sample_clothing_color()

        colors = np.zeros((num_vertices, 3), dtype=np.float32)

        for region, (start, end) in BODY_REGION_APPROX.items():
            actual_end = min(end, num_vertices)
            actual_start = min(start, num_vertices)
            if actual_start >= actual_end:
                continue

            if region in ("head", "hands", "arms"):
                colors[actual_start:actual_end] = skin_tone
            elif region == "torso":
                colors[actual_start:actual_end] = clothing_color
            elif region == "legs":
                # Dark pants by default
                colors[actual_start:actual_end] = np.array([0.2, 0.2, 0.25])

        return torch.from_numpy(colors)

    def sample_full_appearance(self, num_vertices: int = 10475) -> dict:
        """Sample a complete appearance configuration.

        Returns:
            Dict with 'betas', 'vertex_colors', 'skin_tone', 'clothing_color'.
        """
        skin = self.sample_skin_tone()
        clothing = self.sample_clothing_color()
        return {
            "betas": self.sample_body_shape(),
            "vertex_colors": self.create_vertex_colors(num_vertices, skin, clothing),
            "skin_tone": skin,
            "clothing_color": clothing,
        }

    def sample_batch(self, n: int, num_vertices: int = 10475) -> list[dict]:
        """Sample n diverse appearance configurations."""
        return [self.sample_full_appearance(num_vertices) for _ in range(n)]
