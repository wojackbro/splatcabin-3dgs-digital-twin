"""Novel-view renderer for trained 3DGS models.

Renders RGB, depth, and alpha from arbitrary camera viewpoints
using a trained GaussianModel.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch import Tensor


def render_novel_view(
    model,
    K: Tensor,
    c2w: Tensor,
    width: int,
    height: int,
    sh_degree: int = 3,
    bg_color: Optional[Tensor] = None,
) -> dict[str, Tensor]:
    """Render a novel view from a trained GaussianModel.

    Args:
        model: GaussianModel instance with trained parameters.
        K: (3, 3) intrinsics matrix.
        c2w: (4, 4) camera-to-world transform.
        width: Output image width.
        height: Output image height.
        sh_degree: Spherical harmonics degree.
        bg_color: Background color tensor (3,), default white.

    Returns:
        Dict with 'rgb' (H, W, 3), 'depth' (H, W), 'alpha' (H, W, 1).
    """
    try:
        from gsplat.rendering import rasterization
    except ImportError:
        raise ImportError("gsplat not installed. Run: pip install gsplat")

    device = model.means.device
    w2c = torch.inverse(c2w.to(device))
    viewmat = w2c.unsqueeze(0)
    Ks = K.to(device).unsqueeze(0)

    renders, alphas, meta = rasterization(
        means=model.means,
        quats=model.quats / model.quats.norm(dim=-1, keepdim=True),
        scales=torch.exp(model.scales),
        opacities=torch.sigmoid(model.opacities),
        colors=torch.cat([model.sh0, model.shN], dim=1),
        viewmats=viewmat,
        Ks=Ks,
        width=width,
        height=height,
        sh_degree=sh_degree,
        render_mode="RGB+ED",
    )

    rgb = renders[0, ..., :3]
    depth = renders[0, ..., 3:4].squeeze(-1)
    alpha = alphas[0]

    if bg_color is not None:
        bg = bg_color.to(device).view(1, 1, 3)
        rgb = rgb * alpha + bg * (1 - alpha)

    return {"rgb": rgb, "depth": depth, "alpha": alpha}


def render_scene_grid(
    model,
    K: Tensor,
    width: int,
    height: int,
    center: tuple[float, float, float] = (0, 0, 0.5),
    radius: float = 0.5,
    num_views: int = 36,
    sh_degree: int = 3,
) -> list[dict[str, Tensor]]:
    """Render a grid of views around a center point.

    Useful for generating a turntable visualization or sampling
    diverse cabin viewpoints.
    """
    results = []
    for i in range(num_views):
        angle = 2 * np.pi * i / num_views
        x = center[0] + radius * np.cos(angle)
        y = center[1] + radius * np.sin(angle)
        z = center[2]

        cam_pos = torch.tensor([x, y, z], dtype=torch.float32)
        target = torch.tensor(center, dtype=torch.float32)
        forward = target - cam_pos
        forward = forward / forward.norm()
        up = torch.tensor([0, 0, 1], dtype=torch.float32)
        right = torch.cross(forward, up)
        right = right / right.norm()
        up = torch.cross(right, forward)

        c2w = torch.eye(4)
        c2w[:3, 0] = right
        c2w[:3, 1] = up
        c2w[:3, 2] = -forward
        c2w[:3, 3] = cam_pos

        result = render_novel_view(model, K, c2w, width, height, sh_degree)
        results.append(result)

    return results


def render_to_numpy(render_dict: dict[str, Tensor]) -> dict[str, np.ndarray]:
    """Convert render output tensors to numpy arrays for saving/display."""
    out = {}
    for key, val in render_dict.items():
        if isinstance(val, Tensor):
            arr = val.detach().cpu().numpy()
            if key == "rgb":
                arr = np.clip(arr, 0, 1)
            out[key] = arr
    return out
