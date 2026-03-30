"""SMPL-X body model wrapper for generating diverse driver avatars.

Handles loading the SMPL-X model, posing it for driving scenarios,
and sampling body shape variations.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch import Tensor


class BodyModel:
    """Wrapper around SMPL-X for generating in-cabin human meshes."""

    def __init__(
        self,
        model_dir: str | Path = "data/avatars/smplx_models",
        gender: str = "neutral",
        num_betas: int = 10,
        num_pca_comps: int = 12,
        device: str = "cpu",
    ):
        try:
            import smplx
        except ImportError:
            raise ImportError(
                "smplx not installed. Run: pip install smplx\n"
                "Also download SMPL-X models from https://smpl-x.is.tue.mpg.de/"
            )

        self.device = device
        self.num_betas = num_betas

        model_dir = Path(model_dir)
        if not model_dir.exists():
            print(
                f"WARNING: SMPL-X model directory not found at {model_dir}.\n"
                "Download from https://smpl-x.is.tue.mpg.de/ and extract to this path.\n"
                "Using a placeholder that returns dummy meshes."
            )
            self.model = None
            return

        self.model = smplx.create(
            str(model_dir),
            model_type="smplx",
            gender=gender,
            num_betas=num_betas,
            num_pca_comps=num_pca_comps,
            use_face_contour=True,
            batch_size=1,
        ).to(device)

    @property
    def available(self) -> bool:
        return self.model is not None

    def forward(
        self,
        body_pose: Optional[Tensor] = None,
        betas: Optional[Tensor] = None,
        global_orient: Optional[Tensor] = None,
        left_hand_pose: Optional[Tensor] = None,
        right_hand_pose: Optional[Tensor] = None,
        jaw_pose: Optional[Tensor] = None,
        expression: Optional[Tensor] = None,
        transl: Optional[Tensor] = None,
    ) -> dict[str, Tensor]:
        """Run SMPL-X forward pass, return vertices, faces, and joints.

        All inputs are optional; defaults to neutral pose.
        """
        if not self.available:
            return self._dummy_output()

        kwargs = {}
        if body_pose is not None:
            kwargs["body_pose"] = body_pose.to(self.device)
        if betas is not None:
            kwargs["betas"] = betas.to(self.device)
        if global_orient is not None:
            kwargs["global_orient"] = global_orient.to(self.device)
        if left_hand_pose is not None:
            kwargs["left_hand_pose"] = left_hand_pose.to(self.device)
        if right_hand_pose is not None:
            kwargs["right_hand_pose"] = right_hand_pose.to(self.device)
        if jaw_pose is not None:
            kwargs["jaw_pose"] = jaw_pose.to(self.device)
        if expression is not None:
            kwargs["expression"] = expression.to(self.device)
        if transl is not None:
            kwargs["transl"] = transl.to(self.device)

        output = self.model(**kwargs)

        return {
            "vertices": output.vertices,          # (1, V, 3)
            "faces": self.model.faces_tensor,      # (F, 3)
            "joints": output.joints,               # (1, J, 3)
        }

    def sample_body_shape(self, seed: Optional[int] = None) -> Tensor:
        """Sample a random body shape (beta parameters).

        Returns: (1, num_betas) tensor.
        """
        if seed is not None:
            torch.manual_seed(seed)
        betas = torch.randn(1, self.num_betas) * 1.5
        return betas

    def sample_body_shapes(self, n: int, seed: int = 42) -> list[Tensor]:
        """Sample n diverse body shapes."""
        torch.manual_seed(seed)
        return [torch.randn(1, self.num_betas) * 1.5 for _ in range(n)]

    def get_seated_translation(self) -> Tensor:
        """Default translation to place the body in a seated driving position."""
        return torch.tensor([[0.0, 0.0, 0.45]], dtype=torch.float32)

    def _dummy_output(self) -> dict[str, Tensor]:
        """Return dummy mesh when SMPL-X model is not available."""
        n_verts = 10475  # SMPL-X vertex count
        n_faces = 20908
        return {
            "vertices": torch.randn(1, n_verts, 3) * 0.3,
            "faces": torch.zeros(n_faces, 3, dtype=torch.long),
            "joints": torch.randn(1, 127, 3) * 0.2,
        }
