"""Image augmentations for synthetic in-cabin data.

Applies realistic perturbations to composited images to improve
domain generalization when training DMS models.
"""

from __future__ import annotations

import io
from typing import Optional

import cv2
import numpy as np


class ImageAugmentor:
    """Applies photometric and geometric augmentations to synthetic images."""

    def __init__(
        self,
        brightness_range: tuple[float, float] = (0.7, 1.3),
        contrast_range: tuple[float, float] = (0.8, 1.2),
        saturation_range: tuple[float, float] = (0.8, 1.2),
        gaussian_noise_std: float = 0.02,
        jpeg_quality_range: tuple[int, int] = (70, 95),
        ir_probability: float = 0.3,
        seed: Optional[int] = None,
    ):
        self.brightness_range = brightness_range
        self.contrast_range = contrast_range
        self.saturation_range = saturation_range
        self.gaussian_noise_std = gaussian_noise_std
        self.jpeg_quality_range = jpeg_quality_range
        self.ir_probability = ir_probability
        self.rng = np.random.RandomState(seed)

    def augment(self, image: np.ndarray) -> np.ndarray:
        """Apply a random set of augmentations to an image.

        Args:
            image: (H, W, 3) float [0, 1] RGB image.

        Returns:
            Augmented image of same shape and range.
        """
        img = image.copy()

        if self.rng.random() < self.ir_probability:
            img = self._simulate_ir(img)

        img = self._adjust_brightness(img)
        img = self._adjust_contrast(img)
        img = self._adjust_saturation(img)

        if self.rng.random() < 0.5:
            img = self._add_gaussian_noise(img)

        if self.rng.random() < 0.3:
            img = self._jpeg_compress(img)

        if self.rng.random() < 0.2:
            img = self._add_vignette(img)

        return np.clip(img, 0, 1)

    def _adjust_brightness(self, img: np.ndarray) -> np.ndarray:
        factor = self.rng.uniform(*self.brightness_range)
        return img * factor

    def _adjust_contrast(self, img: np.ndarray) -> np.ndarray:
        factor = self.rng.uniform(*self.contrast_range)
        mean = img.mean()
        return (img - mean) * factor + mean

    def _adjust_saturation(self, img: np.ndarray) -> np.ndarray:
        factor = self.rng.uniform(*self.saturation_range)
        gray = np.mean(img, axis=-1, keepdims=True)
        return gray + (img - gray) * factor

    def _add_gaussian_noise(self, img: np.ndarray) -> np.ndarray:
        noise = self.rng.randn(*img.shape).astype(np.float32) * self.gaussian_noise_std
        return img + noise

    def _jpeg_compress(self, img: np.ndarray) -> np.ndarray:
        """Simulate JPEG compression artifacts."""
        quality = self.rng.randint(*self.jpeg_quality_range)
        img_uint8 = (np.clip(img, 0, 1) * 255).astype(np.uint8)
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
        _, encoded = cv2.imencode(".jpg", img_uint8[..., ::-1], encode_param)
        decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        return decoded[..., ::-1].astype(np.float32) / 255.0

    def _simulate_ir(self, img: np.ndarray) -> np.ndarray:
        """Simulate near-infrared camera appearance."""
        r, g, b = img[..., 0], img[..., 1], img[..., 2]
        nir = 0.6 * r + 0.3 * g + 0.1 * b
        intensity = self.rng.uniform(0.6, 1.0)
        nir = nir * intensity
        # Add slight noise characteristic of IR sensors
        noise = self.rng.randn(*nir.shape).astype(np.float32) * 0.01
        nir = np.clip(nir + noise, 0, 1)
        return np.stack([nir, nir, nir], axis=-1)

    def _add_vignette(self, img: np.ndarray) -> np.ndarray:
        """Add vignetting effect common in in-cabin cameras."""
        h, w = img.shape[:2]
        y, x = np.ogrid[:h, :w]
        cy, cx = h / 2, w / 2
        r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
        r_max = np.sqrt(cx ** 2 + cy ** 2)
        vignette = 1.0 - 0.3 * (r / r_max) ** 2
        return img * vignette[..., np.newaxis]
