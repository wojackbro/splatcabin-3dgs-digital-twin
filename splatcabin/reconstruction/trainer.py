"""3D Gaussian Splatting trainer wrapping the gsplat library.

Handles loading COLMAP data, training the Gaussian scene representation,
and saving checkpoints for later rendering.
"""

from __future__ import annotations

import json
import math
import struct
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import Tensor
from tqdm import tqdm


@dataclass
class GaussianModel:
    """Container for Gaussian splatting parameters."""

    means: Tensor        # (N, 3) positions
    scales: Tensor       # (N, 3) log-scales
    quats: Tensor        # (N, 4) rotation quaternions
    opacities: Tensor    # (N,) logit-opacities
    sh0: Tensor          # (N, 1, 3) DC spherical harmonics
    shN: Tensor          # (N, K, 3) higher-order SH coefficients

    def num_gaussians(self) -> int:
        return self.means.shape[0]

    def state_dict(self) -> dict[str, Tensor]:
        return {
            "means": self.means.detach().cpu(),
            "scales": self.scales.detach().cpu(),
            "quats": self.quats.detach().cpu(),
            "opacities": self.opacities.detach().cpu(),
            "sh0": self.sh0.detach().cpu(),
            "shN": self.shN.detach().cpu(),
        }

    @classmethod
    def from_state_dict(cls, sd: dict[str, Tensor], device: str = "cuda") -> GaussianModel:
        return cls(**{k: v.to(device).requires_grad_(True) for k, v in sd.items()})

    def save(self, path: str | Path) -> None:
        torch.save(self.state_dict(), path)

    @classmethod
    def load(cls, path: str | Path, device: str = "cuda") -> GaussianModel:
        sd = torch.load(path, map_location="cpu", weights_only=True)
        return cls.from_state_dict(sd, device)


@dataclass
class ColmapDataset:
    """Dataset loaded from COLMAP sparse reconstruction."""

    images: list[np.ndarray]
    image_names: list[str]
    camtoworlds: Tensor    # (N, 4, 4) camera-to-world transforms
    K: Tensor              # (3, 3) intrinsics matrix
    width: int
    height: int

    @classmethod
    def load(cls, data_dir: str | Path, data_factor: int = 1) -> ColmapDataset:
        """Load images and camera params from COLMAP directory structure."""
        data_dir = Path(data_dir)
        sparse_dir = data_dir / "sparse" / "0"
        image_dir = data_dir / "images"

        cameras = _read_cameras_bin(sparse_dir / "cameras.bin")
        images_meta = _read_images_bin(sparse_dir / "images.bin")

        cam = cameras[1]
        width = cam["width"] // data_factor
        height = cam["height"] // data_factor

        fx = cam["params"][0] / data_factor
        fy = cam["params"][1] / data_factor
        cx = cam["params"][2] / data_factor
        cy = cam["params"][3] / data_factor
        K = torch.tensor([
            [fx, 0, cx],
            [0, fy, cy],
            [0, 0, 1],
        ], dtype=torch.float32)

        loaded_images = []
        names = []
        c2w_list = []

        for img_id in sorted(images_meta.keys()):
            meta = images_meta[img_id]
            img_path = image_dir / meta["name"]
            if not img_path.exists():
                continue

            img = Image.open(img_path).convert("RGB")
            if data_factor > 1:
                img = img.resize((width, height), Image.LANCZOS)
            loaded_images.append(np.array(img))
            names.append(meta["name"])

            qw, qx, qy, qz = meta["qvec"]
            tx, ty, tz = meta["tvec"]
            R = _qvec_to_rotmat([qw, qx, qy, qz])
            t = np.array([tx, ty, tz])
            w2c = np.eye(4)
            w2c[:3, :3] = R
            w2c[:3, 3] = t
            c2w = np.linalg.inv(w2c)
            c2w_list.append(c2w)

        camtoworlds = torch.tensor(np.stack(c2w_list), dtype=torch.float32)
        return cls(loaded_images, names, camtoworlds, K, width, height)


class SplatTrainer:
    """Train a 3D Gaussian Splatting model on COLMAP data."""

    def __init__(
        self,
        dataset: ColmapDataset,
        config: dict,
        device: str = "cuda",
    ):
        self.dataset = dataset
        self.cfg = config.get("gsplat", config)
        self.device = device

        self._images_tensor = torch.stack([
            torch.from_numpy(img).float() / 255.0
            for img in dataset.images
        ]).to(device)

        self.K = dataset.K.to(device)
        self.c2w = dataset.camtoworlds.to(device)
        self.width = dataset.width
        self.height = dataset.height

        self.model: Optional[GaussianModel] = None
        self.optimizers: dict = {}
        self.step = 0

    def initialize_from_points(self, points: Optional[np.ndarray] = None) -> None:
        """Initialize Gaussians from SfM points or random."""
        if points is None:
            n_pts = 5000
            points = np.random.randn(n_pts, 3).astype(np.float32) * 0.5

        n = len(points)
        device = self.device

        means = torch.tensor(points, dtype=torch.float32, device=device)
        scales = torch.full((n, 3), -3.0, device=device)
        quats = torch.zeros((n, 4), device=device)
        quats[:, 0] = 1.0
        opacities = torch.full((n,), 0.5, device=device)
        sh_degree = self.cfg.get("sh_degree", 3)
        sh0 = torch.zeros((n, 1, 3), device=device)
        n_sh = (sh_degree + 1) ** 2 - 1
        shN = torch.zeros((n, n_sh, 3), device=device)

        for p in [means, scales, quats, opacities, sh0, shN]:
            p.requires_grad_(True)

        self.model = GaussianModel(means, scales, quats, opacities, sh0, shN)

        lr = self.cfg.get("lr", {})
        self.optimizers = {
            "means": torch.optim.Adam([self.model.means], lr=lr.get("means", 1.6e-4)),
            "scales": torch.optim.Adam([self.model.scales], lr=lr.get("scales", 5e-3)),
            "quats": torch.optim.Adam([self.model.quats], lr=lr.get("quats", 1e-3)),
            "opacities": torch.optim.Adam([self.model.opacities], lr=lr.get("opacities", 5e-2)),
            "sh0": torch.optim.Adam([self.model.sh0], lr=lr.get("sh0", 2.5e-3)),
            "shN": torch.optim.Adam([self.model.shN], lr=lr.get("shN", 1.25e-4)),
        }

    def render_view(self, idx: int) -> dict[str, Tensor]:
        """Render a single training view using gsplat rasterization.

        Returns dict with 'rgb' (H, W, 3) and optionally 'depth' (H, W).
        """
        try:
            from gsplat.rendering import rasterization
        except ImportError:
            raise ImportError(
                "gsplat not installed. Install with: pip install gsplat"
            )

        c2w = self.c2w[idx]
        w2c = torch.inverse(c2w)
        viewmat = w2c.unsqueeze(0)  # (1, 4, 4)
        Ks = self.K.unsqueeze(0)    # (1, 3, 3)

        renders, alphas, meta = rasterization(
            means=self.model.means,
            quats=self.model.quats / self.model.quats.norm(dim=-1, keepdim=True),
            scales=torch.exp(self.model.scales),
            opacities=torch.sigmoid(self.model.opacities),
            colors=torch.cat([self.model.sh0, self.model.shN], dim=1),
            viewmats=viewmat,
            Ks=Ks,
            width=self.width,
            height=self.height,
            sh_degree=self.cfg.get("sh_degree", 3),
        )

        rgb = renders[0]  # (H, W, 3)
        return {"rgb": rgb, "alpha": alphas[0], "meta": meta}

    def train_step(self, idx: int) -> dict[str, float]:
        """Single training step on one view."""
        gt = self._images_tensor[idx]
        out = self.render_view(idx)
        rgb = out["rgb"]

        l1_loss = F.l1_loss(rgb, gt)

        ssim_w = self.cfg.get("ssim_weight", 0.2)
        if ssim_w > 0:
            from splatcabin.reconstruction.metrics import ssim as compute_ssim
            ssim_val = compute_ssim(
                rgb.permute(2, 0, 1).unsqueeze(0),
                gt.permute(2, 0, 1).unsqueeze(0),
            )
            loss = (1.0 - ssim_w) * l1_loss + ssim_w * (1.0 - ssim_val)
        else:
            loss = l1_loss

        for opt in self.optimizers.values():
            opt.zero_grad()
        loss.backward()
        for opt in self.optimizers.values():
            opt.step()

        self.step += 1
        return {"loss": loss.item(), "l1": l1_loss.item(), "n_gaussians": self.model.num_gaussians()}

    def train(self, iterations: Optional[int] = None) -> list[dict]:
        """Full training loop."""
        iterations = iterations or self.cfg.get("iterations", 30000)
        n_views = len(self.dataset.images)
        history = []

        pbar = tqdm(range(iterations), desc="Training 3DGS")
        for i in pbar:
            idx = i % n_views
            metrics = self.train_step(idx)
            history.append(metrics)

            if i % 100 == 0:
                pbar.set_postfix(
                    loss=f"{metrics['loss']:.4f}",
                    n_gs=metrics["n_gaussians"],
                )

        return history

    def save_model(self, path: str | Path) -> None:
        """Save trained Gaussian model."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.model.save(path)
        print(f"Saved model ({self.model.num_gaussians()} Gaussians) to {path}")


# --- COLMAP binary readers ---

def _read_cameras_bin(path: Path) -> dict:
    cameras = {}
    with open(path, "rb") as f:
        num_cameras = struct.unpack("<Q", f.read(8))[0]
        for _ in range(num_cameras):
            camera_id = struct.unpack("<I", f.read(4))[0]
            model_id = struct.unpack("<i", f.read(4))[0]
            width = struct.unpack("<Q", f.read(8))[0]
            height = struct.unpack("<Q", f.read(8))[0]
            num_params = {0: 3, 1: 4, 2: 4, 3: 5, 4: 4, 5: 5}.get(model_id, 4)
            params = struct.unpack(f"<{num_params}d", f.read(8 * num_params))
            cameras[camera_id] = {
                "model_id": model_id, "width": width, "height": height,
                "params": list(params),
            }
    return cameras


def _read_images_bin(path: Path) -> dict:
    images = {}
    with open(path, "rb") as f:
        num_images = struct.unpack("<Q", f.read(8))[0]
        for _ in range(num_images):
            image_id = struct.unpack("<I", f.read(4))[0]
            qvec = struct.unpack("<4d", f.read(32))
            tvec = struct.unpack("<3d", f.read(24))
            camera_id = struct.unpack("<I", f.read(4))[0]
            name = b""
            while True:
                c = f.read(1)
                if c == b"\x00":
                    break
                name += c
            num_points2d = struct.unpack("<Q", f.read(8))[0]
            f.read(num_points2d * 24)  # skip 2D points
            images[image_id] = {
                "qvec": qvec, "tvec": tvec,
                "camera_id": camera_id, "name": name.decode("utf-8"),
            }
    return images


def _qvec_to_rotmat(qvec: list[float]) -> np.ndarray:
    """Convert quaternion (w, x, y, z) to 3x3 rotation matrix."""
    w, x, y, z = qvec
    R = np.array([
        [1 - 2*y*y - 2*z*z, 2*x*y - 2*w*z, 2*x*z + 2*w*y],
        [2*x*y + 2*w*z, 1 - 2*x*x - 2*z*z, 2*y*z - 2*w*x],
        [2*x*z - 2*w*y, 2*y*z + 2*w*x, 1 - 2*x*x - 2*y*y],
    ])
    return R
