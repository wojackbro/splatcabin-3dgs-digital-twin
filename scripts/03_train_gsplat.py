#!/usr/bin/env python3
"""Train 3D Gaussian Splatting on COLMAP data.

Usage:
    python scripts/03_train_gsplat.py --data-dir data/colmap --config configs/default.yaml
"""

import argparse
import json
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from splatcabin.reconstruction.trainer import ColmapDataset, SplatTrainer
from splatcabin.utils.io import load_config


def main():
    parser = argparse.ArgumentParser(description="Train 3DGS model")
    parser.add_argument("--data-dir", default="data/colmap")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--output", default=None)
    parser.add_argument("--iterations", type=int, default=None)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    config = load_config(args.config)
    gsplat_cfg = config["gsplat"]

    data_dir = args.data_dir or gsplat_cfg["data_dir"]
    output = args.output or gsplat_cfg["result_dir"]
    iterations = args.iterations or gsplat_cfg["iterations"]
    data_factor = gsplat_cfg.get("data_factor", 1)

    print(f"Loading COLMAP data from {data_dir}...")
    dataset = ColmapDataset.load(data_dir, data_factor=data_factor)
    print(f"Loaded {len(dataset.images)} images ({dataset.width}x{dataset.height})")

    trainer = SplatTrainer(dataset, config, device=args.device)
    trainer.initialize_from_points()
    print(f"Initialized {trainer.model.num_gaussians()} Gaussians")

    print(f"Training for {iterations} iterations...")
    history = trainer.train(iterations)

    model_path = os.path.join(output, "model.pt")
    trainer.save_model(model_path)

    history_path = os.path.join(output, "training_history.json")
    os.makedirs(output, exist_ok=True)
    with open(history_path, "w") as f:
        json.dump(history[-100:], f, indent=2)  # save last 100 steps
    print(f"Training complete. Model saved to {model_path}")


if __name__ == "__main__":
    main()
