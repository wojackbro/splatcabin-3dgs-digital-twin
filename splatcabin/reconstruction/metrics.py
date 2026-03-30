"""Image quality metrics for evaluating 3DGS reconstruction.

Implements PSNR, SSIM, and LPIPS for comparing rendered vs ground truth images.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor


def psnr(pred: Tensor, target: Tensor, max_val: float = 1.0) -> Tensor:
    """Compute Peak Signal-to-Noise Ratio.

    Args:
        pred: Predicted image (B, C, H, W) or (C, H, W), range [0, max_val].
        target: Ground truth image, same shape.
        max_val: Maximum pixel value.
    """
    mse = F.mse_loss(pred, target)
    if mse == 0:
        return torch.tensor(float("inf"))
    return 10.0 * torch.log10(max_val**2 / mse)


def ssim(
    pred: Tensor,
    target: Tensor,
    window_size: int = 11,
    C1: float = 0.01**2,
    C2: float = 0.03**2,
) -> Tensor:
    """Compute Structural Similarity Index (SSIM).

    Args:
        pred: (B, C, H, W) predicted image in [0, 1].
        target: (B, C, H, W) ground truth image in [0, 1].
    """
    if pred.dim() == 3:
        pred = pred.unsqueeze(0)
        target = target.unsqueeze(0)

    channels = pred.shape[1]
    kernel = _gaussian_kernel(window_size, 1.5, channels, pred.device)

    mu1 = F.conv2d(pred, kernel, padding=window_size // 2, groups=channels)
    mu2 = F.conv2d(target, kernel, padding=window_size // 2, groups=channels)
    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu12 = mu1 * mu2

    sigma1_sq = F.conv2d(pred * pred, kernel, padding=window_size // 2, groups=channels) - mu1_sq
    sigma2_sq = F.conv2d(target * target, kernel, padding=window_size // 2, groups=channels) - mu2_sq
    sigma12 = F.conv2d(pred * target, kernel, padding=window_size // 2, groups=channels) - mu12

    numerator = (2 * mu12 + C1) * (2 * sigma12 + C2)
    denominator = (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
    ssim_map = numerator / denominator
    return ssim_map.mean()


def lpips(
    pred: Tensor,
    target: Tensor,
    net: str = "vgg",
    _lpips_model: list = [],
) -> Tensor:
    """Compute LPIPS perceptual distance.

    Lazily loads the LPIPS model on first call.

    Args:
        pred: (B, 3, H, W) in [0, 1].
        target: (B, 3, H, W) in [0, 1].
        net: Network backbone ('vgg' or 'alex').
    """
    import lpips as lpips_lib

    if not _lpips_model:
        _lpips_model.append(lpips_lib.LPIPS(net=net).to(pred.device).eval())

    model = _lpips_model[0].to(pred.device)
    pred_scaled = pred * 2 - 1
    target_scaled = target * 2 - 1

    with torch.no_grad():
        return model(pred_scaled, target_scaled).mean()


def evaluate_reconstruction(
    pred: Tensor,
    target: Tensor,
    compute_lpips: bool = True,
) -> dict[str, float]:
    """Compute all reconstruction metrics.

    Args:
        pred: (B, C, H, W) or (C, H, W) predicted image in [0, 1].
        target: Same shape as pred.
        compute_lpips: Whether to compute LPIPS (slower, needs network).
    """
    if pred.dim() == 3:
        pred = pred.unsqueeze(0)
        target = target.unsqueeze(0)

    results = {
        "psnr": psnr(pred, target).item(),
        "ssim": ssim(pred, target).item(),
    }
    if compute_lpips:
        results["lpips"] = lpips(pred, target).item()
    return results


def _gaussian_kernel(
    size: int, sigma: float, channels: int, device: torch.device,
) -> Tensor:
    """Create a Gaussian kernel for SSIM computation."""
    coords = torch.arange(size, dtype=torch.float32, device=device) - size // 2
    g = torch.exp(-coords**2 / (2 * sigma**2))
    g = g / g.sum()
    kernel_2d = g.outer(g)
    kernel = kernel_2d.unsqueeze(0).unsqueeze(0).expand(channels, 1, size, size)
    return kernel.contiguous()
