#!/usr/bin/env python3
"""Generate synthetic driver monitoring dataset.

Usage:
    python scripts/04_generate_dataset.py --config configs/default.yaml --num-samples 10000
"""

import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from splatcabin.generation.pipeline import SyntheticDataPipeline
from splatcabin.utils.io import load_config


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic DMS dataset")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--num-samples", type=int, default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--scene-model", default=None,
                        help="Path to trained 3DGS model (model.pt)")
    parser.add_argument("--smplx-dir", default=None,
                        help="Path to SMPL-X model directory")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    config = load_config(args.config)
    gen_cfg = config["generation"]

    num_samples = args.num_samples or gen_cfg.get("num_samples", 10000)
    output_dir = args.output_dir or gen_cfg.get("output_dir", "data/synthetic")

    scene_model = None
    scene_K = None
    if args.scene_model and os.path.exists(args.scene_model):
        from splatcabin.reconstruction.trainer import GaussianModel
        scene_model = GaussianModel.load(args.scene_model, device=args.device)
        print(f"Loaded scene model: {scene_model.num_gaussians()} Gaussians")

    body_model = None
    avatar_renderer = None
    smplx_dir = args.smplx_dir or config["avatar"]["smplx"]["model_dir"]
    try:
        from splatcabin.avatar.body_model import BodyModel
        body_model = BodyModel(model_dir=smplx_dir, device=args.device)
        if body_model.available:
            from splatcabin.avatar.renderer import AvatarRenderer
            img_size = tuple(config.get("avatar_rendering", {}).get(
                "image_size", [1024, 768]))
            avatar_renderer = AvatarRenderer(
                image_size=img_size, device=args.device)
            print("SMPL-X body model and renderer loaded")
        else:
            print("SMPL-X models not found. Using dummy avatars.")
    except Exception as e:
        print(f"Could not load avatar system: {e}. Using dummy mode.")

    pipeline = SyntheticDataPipeline(
        config=config,
        body_model=body_model,
        avatar_renderer=avatar_renderer,
        scene_model=scene_model,
        scene_K=scene_K,
        device=args.device,
    )

    stats = pipeline.generate_dataset(
        num_samples=num_samples,
        output_dir=output_dir,
    )
    print(f"\nDataset generation complete: {stats}")


if __name__ == "__main__":
    main()
