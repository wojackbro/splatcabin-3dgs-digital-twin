"""Depth-aware compositor for merging avatar renders with 3DGS cabin backgrounds.

The core contribution: combine a photorealistic 3DGS-rendered car interior
background with SMPL-X avatar renders using depth-based ordering to produce
realistic composite images with perfect ground truth.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch
from torch import Tensor


class DepthCompositor:
    """Composite avatar renders onto 3DGS cabin backgrounds using depth ordering."""

    def __init__(self, blend_edge_pixels: int = 3):
        """
        Args:
            blend_edge_pixels: Number of pixels to feather at avatar edges
                to reduce hard compositing artifacts.
        """
        self.blend_edge_pixels = blend_edge_pixels

    def composite(
        self,
        bg_rgb: np.ndarray,
        bg_depth: np.ndarray,
        avatar_rgb: np.ndarray,
        avatar_depth: np.ndarray,
        avatar_mask: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Composite avatar onto cabin background using depth ordering.

        Where the avatar is closer to the camera than the background,
        use the avatar pixels. Where the background is closer (e.g.,
        the steering wheel in front of the driver's hands), use background.

        Args:
            bg_rgb: (H, W, 3) cabin background in [0, 1] float.
            bg_depth: (H, W) cabin depth map (distance from camera).
            avatar_rgb: (H, W, 3) avatar render in [0, 1] float.
            avatar_depth: (H, W) avatar depth map.
            avatar_mask: (H, W) binary mask where avatar is present.

        Returns:
            Dict with 'rgb', 'depth', 'mask' (all HW or HWC numpy arrays).
        """
        avatar_mask = avatar_mask.astype(bool)

        # Feather edges for smoother blending
        alpha = self._compute_alpha(avatar_mask)

        # Depth-based visibility: avatar visible where it's closer than background
        avatar_closer = np.zeros_like(avatar_mask, dtype=bool)
        valid_avatar = avatar_mask & (avatar_depth > 0)
        valid_bg = bg_depth > 0

        # Where both have valid depth, compare
        both_valid = valid_avatar & valid_bg
        avatar_closer[both_valid] = avatar_depth[both_valid] < bg_depth[both_valid]
        # Where only avatar has valid depth (no background), show avatar
        avatar_closer[valid_avatar & ~valid_bg] = True
        # Where background has no depth but avatar does, show avatar
        avatar_closer[valid_avatar & (bg_depth <= 0)] = True

        # Combine alpha with depth visibility
        effective_alpha = alpha * avatar_closer.astype(np.float32)
        effective_alpha = effective_alpha[..., np.newaxis]  # (H, W, 1)

        # Composite RGB
        composite_rgb = (
            avatar_rgb * effective_alpha + bg_rgb * (1 - effective_alpha)
        )
        composite_rgb = np.clip(composite_rgb, 0, 1)

        # Composite depth
        composite_depth = np.where(
            avatar_closer & avatar_mask,
            avatar_depth,
            bg_depth,
        )

        # Final person mask
        person_mask = (effective_alpha[..., 0] > 0.5).astype(np.float32)

        return {
            "rgb": composite_rgb,
            "depth": composite_depth,
            "mask": person_mask,
        }

    def composite_simple(
        self,
        bg_rgb: np.ndarray,
        avatar_rgb: np.ndarray,
        avatar_mask: np.ndarray,
    ) -> np.ndarray:
        """Simple alpha-based compositing without depth (fallback).

        Use when depth maps are not available.
        """
        alpha = self._compute_alpha(avatar_mask)[..., np.newaxis]
        composite = avatar_rgb * alpha + bg_rgb * (1 - alpha)
        return np.clip(composite, 0, 1)

    def _compute_alpha(self, mask: np.ndarray) -> np.ndarray:
        """Compute soft alpha from binary mask with edge feathering."""
        if self.blend_edge_pixels <= 0:
            return mask.astype(np.float32)

        import cv2
        mask_uint8 = (mask.astype(np.uint8) * 255)
        kernel_size = self.blend_edge_pixels * 2 + 1
        alpha = cv2.GaussianBlur(
            mask_uint8, (kernel_size, kernel_size), self.blend_edge_pixels
        )
        return alpha.astype(np.float32) / 255.0
