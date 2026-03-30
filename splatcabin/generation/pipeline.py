"""Full synthetic dataset generation pipeline.

Orchestrates: scene rendering + avatar sampling + composition + annotation
to produce a complete labeled dataset for DMS training.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from tqdm import tqdm

from splatcabin.avatar.appearance import AppearanceSampler
from splatcabin.avatar.pose_library import (
    POSE_REGISTRY,
    POSE_TO_ACTION,
    add_pose_noise,
    get_global_orient_seated,
    get_jaw_pose_open,
)
from splatcabin.composition.augmentation import ImageAugmentor
from splatcabin.composition.camera import CameraSampler
from splatcabin.composition.compositor import DepthCompositor
from splatcabin.generation.annotations import create_annotation
from splatcabin.utils.io import ensure_dir, save_image, save_json


class SyntheticDataPipeline:
    """End-to-end synthetic data generation for driver monitoring."""

    def __init__(
        self,
        config: dict,
        body_model=None,
        avatar_renderer=None,
        scene_model=None,
        scene_K=None,
        device: str = "cuda",
    ):
        """
        Args:
            config: Full config dict.
            body_model: BodyModel instance (SMPL-X wrapper).
            avatar_renderer: AvatarRenderer instance (PyTorch3D).
            scene_model: Trained GaussianModel for cabin background.
            scene_K: (3, 3) camera intrinsics for the 3DGS scene.
            device: Torch device.
        """
        self.config = config
        self.gen_cfg = config.get("generation", {})
        self.device = device

        self.body_model = body_model
        self.avatar_renderer = avatar_renderer
        self.scene_model = scene_model
        self.scene_K = scene_K

        self.compositor = DepthCompositor(blend_edge_pixels=3)
        self.augmentor = ImageAugmentor(
            **config.get("composition", {}).get("augmentation", {}),
        )
        self.camera_sampler = CameraSampler()
        self.appearance_sampler = AppearanceSampler()

    def generate_dataset(
        self,
        num_samples: int = 10000,
        output_dir: str = "data/synthetic",
    ) -> dict:
        """Generate the full synthetic dataset.

        Args:
            num_samples: Total number of images to generate.
            output_dir: Root directory for output.

        Returns:
            Dict with dataset metadata and statistics.
        """
        output_dir = Path(output_dir)
        images_dir = ensure_dir(output_dir / "images")
        depth_dir = ensure_dir(output_dir / "depth")
        mask_dir = ensure_dir(output_dir / "masks")

        pose_names = list(POSE_REGISTRY.keys())
        annotations = []
        stats = {"per_class": {}, "total": 0, "elapsed_seconds": 0}

        start_time = time.time()

        for sample_id in tqdm(range(num_samples), desc="Generating synthetic data"):
            pose_name = pose_names[sample_id % len(pose_names)]
            pose_fn = POSE_REGISTRY[pose_name]
            body_pose = add_pose_noise(pose_fn(), std=0.05)

            appearance = self.appearance_sampler.sample_full_appearance()
            camera = self.camera_sampler.sample()
            c2w_tensor = camera["c2w_tensor"]

            result = self._generate_single(
                body_pose=body_pose,
                betas=appearance["betas"],
                vertex_colors=appearance["vertex_colors"],
                c2w=c2w_tensor,
                K=self.scene_K,
                pose_name=pose_name,
            )

            if result is None:
                continue

            rgb_path = f"images/{sample_id:06d}.png"
            save_image(result["rgb"], images_dir / f"{sample_id:06d}.png")

            if result.get("depth") is not None:
                np.save(depth_dir / f"{sample_id:06d}.npy", result["depth"])

            if result.get("mask") is not None:
                mask_uint8 = (result["mask"] * 255).astype(np.uint8)
                save_image(
                    np.stack([mask_uint8] * 3, axis=-1),
                    mask_dir / f"{sample_id:06d}.png",
                )

            annotation = create_annotation(
                sample_id=sample_id,
                image_path=rgb_path,
                pose_name=pose_name,
                mask=result.get("mask", np.zeros((768, 1024))),
                joints_3d=result.get("joints"),
                K=self.scene_K,
                c2w=c2w_tensor,
            )
            annotations.append(annotation)

            action = annotation["action_name"]
            stats["per_class"][action] = stats["per_class"].get(action, 0) + 1
            stats["total"] = len(annotations)

        stats["elapsed_seconds"] = time.time() - start_time

        self._save_splits(annotations, output_dir)
        save_json(stats, output_dir / "stats.json")

        print(f"\nGenerated {len(annotations)} samples in {stats['elapsed_seconds']:.1f}s")
        print(f"Class distribution: {stats['per_class']}")
        return stats

    def _generate_single(
        self,
        body_pose: torch.Tensor,
        betas: torch.Tensor,
        vertex_colors: torch.Tensor,
        c2w: torch.Tensor,
        K: Optional[torch.Tensor],
        pose_name: str,
    ) -> Optional[dict]:
        """Generate a single composite image.

        Returns:
            Dict with 'rgb', 'depth', 'mask', 'joints' or None on failure.
        """
        # Generate avatar mesh
        if self.body_model is not None and self.body_model.available:
            body_output = self.body_model.forward(
                body_pose=body_pose,
                betas=betas,
                global_orient=get_global_orient_seated(),
                transl=self.body_model.get_seated_translation(),
            )
        else:
            from splatcabin.avatar.body_model import BodyModel
            dummy = BodyModel.__new__(BodyModel)
            dummy.model = None
            body_output = dummy._dummy_output()

        vertices = body_output["vertices"]
        faces = body_output["faces"]
        joints = body_output.get("joints")

        # Render avatar
        if self.avatar_renderer is not None:
            avatar_render = self.avatar_renderer.render_from_c2w(
                vertices, faces, vertex_colors, c2w,
            )
            avatar_rgb = avatar_render["rgb"].detach().cpu().numpy()
            avatar_depth = avatar_render["depth"].detach().cpu().numpy()
            avatar_mask = avatar_render["mask"].detach().cpu().numpy()
        else:
            h, w = self.gen_cfg.get("image_size", [768, 1024])
            avatar_rgb = np.random.rand(h, w, 3).astype(np.float32) * 0.3
            avatar_depth = np.ones((h, w), dtype=np.float32)
            avatar_mask = np.zeros((h, w), dtype=np.float32)
            avatar_mask[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4] = 1.0

        # Render cabin background
        if self.scene_model is not None and K is not None:
            from splatcabin.reconstruction.renderer import render_novel_view, render_to_numpy
            scene_out = render_novel_view(
                self.scene_model, K, c2w,
                width=avatar_rgb.shape[1], height=avatar_rgb.shape[0],
            )
            scene_np = render_to_numpy(scene_out)
            bg_rgb = scene_np["rgb"]
            bg_depth = scene_np["depth"]
        else:
            bg_rgb = np.ones_like(avatar_rgb) * 0.3
            bg_depth = np.ones_like(avatar_depth) * 10.0

        # Composite
        composite = self.compositor.composite(
            bg_rgb, bg_depth, avatar_rgb, avatar_depth, avatar_mask,
        )

        # Augment
        composite["rgb"] = self.augmentor.augment(composite["rgb"])

        composite["joints"] = joints
        return composite

    def _save_splits(self, annotations: list[dict], output_dir: Path) -> None:
        """Split annotations into train/val/test and save."""
        n = len(annotations)
        train_ratio = self.gen_cfg.get("train_ratio", 0.8)
        val_ratio = self.gen_cfg.get("val_ratio", 0.1)

        indices = np.arange(n)
        np.random.shuffle(indices)

        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)

        splits = {
            "train": [annotations[i] for i in indices[:n_train]],
            "val": [annotations[i] for i in indices[n_train : n_train + n_val]],
            "test": [annotations[i] for i in indices[n_train + n_val :]],
        }

        for split_name, split_data in splits.items():
            save_json(split_data, output_dir / f"{split_name}.json")
            print(f"  {split_name}: {len(split_data)} samples")
