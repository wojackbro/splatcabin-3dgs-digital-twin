"""Render SMPL-X meshes to RGB + depth + segmentation using PyTorch3D.

Produces avatar images on a black background for later composition
with the 3DGS cabin background.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch
from torch import Tensor


class AvatarRenderer:
    """Renders SMPL-X meshes to images using PyTorch3D."""

    def __init__(
        self,
        image_size: tuple[int, int] = (1024, 768),
        device: str = "cuda",
        ambient: float = 0.4,
        diffuse: float = 0.6,
        specular: float = 0.2,
    ):
        try:
            import pytorch3d
        except ImportError:
            raise ImportError(
                "pytorch3d not installed. Install with:\n"
                "  pip install pytorch3d  (or build from source)"
            )

        self.image_size = image_size
        self.device = device
        self.ambient = ambient
        self.diffuse = diffuse
        self.specular = specular

        self._setup_renderer()

    def _setup_renderer(self) -> None:
        """Initialize the PyTorch3D renderer pipeline."""
        from pytorch3d.renderer import (
            AmbientLights,
            MeshRasterizer,
            MeshRenderer,
            RasterizationSettings,
            SoftPhongShader,
            TexturesVertex,
        )

        h, w = self.image_size
        raster_settings = RasterizationSettings(
            image_size=(h, w),
            blur_radius=0.0,
            faces_per_pixel=1,
            bin_size=0,
        )

        self.rasterizer = MeshRasterizer(raster_settings=raster_settings)

        lights = AmbientLights(device=self.device)
        self.shader = SoftPhongShader(
            device=self.device,
            lights=lights,
        )

        self.renderer = MeshRenderer(
            rasterizer=self.rasterizer,
            shader=self.shader,
        )

    def render(
        self,
        vertices: Tensor,
        faces: Tensor,
        vertex_colors: Optional[Tensor] = None,
        camera_R: Optional[Tensor] = None,
        camera_T: Optional[Tensor] = None,
        K: Optional[Tensor] = None,
    ) -> dict[str, Tensor]:
        """Render a mesh to RGB, depth, and segmentation mask.

        Args:
            vertices: (1, V, 3) vertex positions.
            faces: (F, 3) face indices.
            vertex_colors: (V, 3) or (1, V, 3) per-vertex colors in [0, 1].
            camera_R: (1, 3, 3) camera rotation matrix.
            camera_T: (1, 3) camera translation.
            K: (1, 4, 4) or (3, 3) intrinsic matrix (optional, uses default perspective).

        Returns:
            Dict with:
              'rgb': (H, W, 3) float [0, 1]
              'depth': (H, W) float
              'mask': (H, W) binary segmentation mask
        """
        from pytorch3d.renderer import (
            FoVPerspectiveCameras,
            PerspectiveCameras,
            TexturesVertex,
            look_at_view_transform,
        )
        from pytorch3d.structures import Meshes

        device = self.device
        vertices = vertices.to(device)
        faces = faces.to(device)

        if vertex_colors is None:
            vertex_colors = torch.ones_like(vertices) * 0.7
        if vertex_colors.dim() == 2:
            vertex_colors = vertex_colors.unsqueeze(0)
        vertex_colors = vertex_colors.to(device)

        textures = TexturesVertex(verts_features=vertex_colors)
        meshes = Meshes(verts=vertices, faces=faces.unsqueeze(0), textures=textures)

        if camera_R is not None and camera_T is not None:
            cameras = PerspectiveCameras(
                R=camera_R.to(device),
                T=camera_T.to(device),
                device=device,
            )
        else:
            R, T = look_at_view_transform(dist=1.5, elev=10, azim=0)
            cameras = FoVPerspectiveCameras(R=R, T=T, device=device)

        # Render RGB
        images = self.renderer(meshes, cameras=cameras)
        rgb = images[0, ..., :3]  # (H, W, 3)

        # Render depth via rasterizer
        fragments = self.rasterizer(meshes, cameras=cameras)
        depth = fragments.zbuf[0, ..., 0]  # (H, W)

        # Binary mask from depth
        mask = (depth > 0).float()

        return {
            "rgb": rgb.clamp(0, 1),
            "depth": depth,
            "mask": mask,
        }

    def render_from_c2w(
        self,
        vertices: Tensor,
        faces: Tensor,
        vertex_colors: Optional[Tensor],
        c2w: Tensor,
    ) -> dict[str, Tensor]:
        """Render using a camera-to-world transform (matching 3DGS convention).

        Args:
            c2w: (4, 4) camera-to-world transform matrix.
        """
        w2c = torch.inverse(c2w.to(self.device))
        R = w2c[:3, :3].unsqueeze(0)
        T = w2c[:3, 3].unsqueeze(0)
        return self.render(vertices, faces, vertex_colors, camera_R=R, camera_T=T)

    def to_numpy(self, render_dict: dict[str, Tensor]) -> dict[str, np.ndarray]:
        """Convert render outputs to numpy."""
        return {
            key: val.detach().cpu().numpy() if isinstance(val, Tensor) else val
            for key, val in render_dict.items()
        }
