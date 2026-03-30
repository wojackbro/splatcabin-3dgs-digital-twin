"""Camera viewpoint sampling for in-cabin DMS cameras.

Samples realistic camera positions matching typical Driver Monitoring
System installations (A-pillar, rearview mirror area, steering column).
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
import torch
from torch import Tensor


# Typical DMS camera mounting positions (in cabin-centric coordinates)
# Origin at driver seat center, X=right, Y=up, Z=forward
DMS_CAMERA_CONFIGS = {
    "a_pillar": {
        "position": np.array([0.35, 0.45, 0.15]),
        "look_at": np.array([0.0, 0.3, 0.0]),
        "fov": 65.0,
        "description": "Mounted on A-pillar, looking at driver from upper-right",
    },
    "rearview_mirror": {
        "position": np.array([0.0, 0.55, 0.25]),
        "look_at": np.array([0.0, 0.2, -0.1]),
        "fov": 60.0,
        "description": "Behind rearview mirror, frontal view of driver",
    },
    "steering_column": {
        "position": np.array([0.0, 0.25, 0.15]),
        "look_at": np.array([0.0, 0.35, -0.05]),
        "fov": 70.0,
        "description": "Top of steering column, looking up at driver face",
    },
    "center_console": {
        "position": np.array([0.2, 0.3, 0.2]),
        "look_at": np.array([0.0, 0.3, 0.0]),
        "fov": 55.0,
        "description": "Center console area, angled view of driver",
    },
}


def _look_at_matrix(
    eye: np.ndarray,
    target: np.ndarray,
    up: np.ndarray = np.array([0.0, 1.0, 0.0]),
) -> np.ndarray:
    """Compute 4x4 camera-to-world matrix using look-at convention."""
    forward = target - eye
    forward = forward / np.linalg.norm(forward)
    right = np.cross(forward, up)
    right = right / (np.linalg.norm(right) + 1e-8)
    actual_up = np.cross(right, forward)

    c2w = np.eye(4)
    c2w[:3, 0] = right
    c2w[:3, 1] = actual_up
    c2w[:3, 2] = -forward
    c2w[:3, 3] = eye
    return c2w


class CameraSampler:
    """Samples DMS camera viewpoints for synthetic data generation."""

    def __init__(
        self,
        configs: Optional[dict] = None,
        position_noise_std: float = 0.03,
        angle_noise_deg: float = 3.0,
        seed: int = 42,
    ):
        """
        Args:
            configs: Dict of camera configs. Uses DMS_CAMERA_CONFIGS by default.
            position_noise_std: Std dev for position perturbation (meters).
            angle_noise_deg: Std dev for look-at perturbation (degrees).
            seed: Random seed.
        """
        self.configs = configs or DMS_CAMERA_CONFIGS
        self.position_noise_std = position_noise_std
        self.angle_noise_deg = angle_noise_deg
        self.rng = np.random.RandomState(seed)

    def sample(self, config_name: Optional[str] = None) -> dict:
        """Sample a single camera viewpoint.

        Args:
            config_name: Name of camera config, or None to pick randomly.

        Returns:
            Dict with 'c2w' (4x4 numpy), 'fov', 'name'.
        """
        if config_name is None:
            config_name = self.rng.choice(list(self.configs.keys()))
        cfg = self.configs[config_name]

        pos = cfg["position"].copy()
        pos += self.rng.randn(3) * self.position_noise_std

        look_at = cfg["look_at"].copy()
        angle_noise_rad = math.radians(self.angle_noise_deg)
        look_at += self.rng.randn(3) * angle_noise_rad * 0.1

        c2w = _look_at_matrix(pos, look_at)

        return {
            "c2w": c2w,
            "c2w_tensor": torch.from_numpy(c2w).float(),
            "fov": cfg["fov"],
            "name": config_name,
        }

    def sample_batch(self, n: int) -> list[dict]:
        """Sample n camera viewpoints, cycling through configs."""
        names = list(self.configs.keys())
        results = []
        for i in range(n):
            name = names[i % len(names)]
            results.append(self.sample(name))
        return results

    def get_intrinsics(
        self,
        fov: float,
        width: int = 1024,
        height: int = 768,
    ) -> Tensor:
        """Compute 3x3 intrinsics matrix from FOV.

        Args:
            fov: Horizontal field of view in degrees.
            width: Image width.
            height: Image height.
        """
        fx = width / (2 * math.tan(math.radians(fov) / 2))
        fy = fx
        cx = width / 2.0
        cy = height / 2.0
        return torch.tensor([
            [fx, 0, cx],
            [0, fy, cy],
            [0, 0, 1],
        ], dtype=torch.float32)
