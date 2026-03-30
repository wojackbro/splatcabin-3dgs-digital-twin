#!/usr/bin/env python3
"""Run ablation studies for the SplatCabin paper.

Evaluates the effect of:
1. Number of synthetic training samples
2. Pose diversity
3. Appearance diversity
4. Augmentation strategies

Usage:
    python scripts/07_ablations.py --config configs/default.yaml
"""

import argparse
import json
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from splatcabin.data.dataset import get_dataset
from splatcabin.downstream.evaluate import evaluate_model
from splatcabin.downstream.model import create_dms_model
from splatcabin.downstream.train import DMSTrainer
from splatcabin.utils.io import load_config, save_json
from splatcabin.utils.visualization import plot_ablation_results


def run_dataset_size_ablation(
    config: dict,
    synthetic_dir: str,
    eval_dataset,
    sizes: list[int],
    device: str = "cuda",
    output_dir: str = "results/ablations",
) -> dict:
    """Ablation: effect of number of synthetic training samples."""
    results = {}
    for n in sizes:
        print(f"\n--- Dataset size ablation: n={n} ---")
        train_ds = get_dataset("splatcabin", synthetic_dir, split="train", max_samples=n)
        val_ds = get_dataset("splatcabin", synthetic_dir, split="val")

        run_dir = os.path.join(output_dir, f"size_{n}")
        trainer = DMSTrainer(config, train_ds, val_ds, device, run_dir)

        # Use fewer epochs for smaller datasets
        epochs = min(config["downstream"]["training"]["epochs"], 30)
        trainer.train(epochs)

        model_path = os.path.join(run_dir, "best_model.pt")
        if os.path.exists(model_path):
            ckpt = torch.load(model_path, map_location=device, weights_only=False)
            model_cfg = config["downstream"]["model"]
            model = create_dms_model(
                model_cfg["architectures"][0],
                model_cfg["num_classes"],
                pretrained=False,
            ).to(device)
            model.load_state_dict(ckpt["model_state_dict"])

            eval_result = evaluate_model(model, eval_dataset, device)
            results[n] = {
                "accuracy": eval_result["accuracy"],
                "f1_macro": eval_result["f1_macro"],
            }
            print(f"  n={n}: Acc={eval_result['accuracy']:.2f}%, F1={eval_result['f1_macro']:.4f}")

    return results


def main():
    parser = argparse.ArgumentParser(description="Run ablation studies")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--synthetic-dir", default="data/synthetic")
    parser.add_argument("--eval-data", default="statefarm")
    parser.add_argument("--eval-dir", default="data/real_datasets/statefarm")
    parser.add_argument("--output-dir", default="results/ablations")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    config = load_config(args.config)
    os.makedirs(args.output_dir, exist_ok=True)

    eval_dataset = get_dataset(args.eval_data, args.eval_dir, split="test")
    print(f"Evaluation: {args.eval_data} ({len(eval_dataset)} samples)")

    # --- Ablation 1: Dataset Size ---
    ablation_cfg = config["downstream"].get("ablation", {})
    sizes = ablation_cfg.get("dataset_sizes", [500, 1000, 2000, 5000, 10000])

    print("\n" + "=" * 60)
    print("ABLATION 1: Effect of Synthetic Dataset Size")
    print("=" * 60)

    size_results = run_dataset_size_ablation(
        config, args.synthetic_dir, eval_dataset,
        sizes=sizes, device=args.device,
        output_dir=os.path.join(args.output_dir, "dataset_size"),
    )

    if size_results:
        x_vals = sorted(size_results.keys())
        plot_ablation_results(
            x_vals,
            {
                "Accuracy": [size_results[x]["accuracy"] for x in x_vals],
                "F1 Score": [size_results[x]["f1_macro"] * 100 for x in x_vals],
            },
            xlabel="Number of Synthetic Samples",
            ylabel="Score (%)",
            save_path=os.path.join(args.output_dir, "ablation_dataset_size.png"),
        )

    all_results = {"dataset_size": size_results}
    save_json(all_results, os.path.join(args.output_dir, "ablation_results.json"))
    print(f"\nAblation results saved to {args.output_dir}")


if __name__ == "__main__":
    main()
