#!/usr/bin/env python3
"""Evaluate trained DMS models on real-world datasets.

Usage:
    # Evaluate synthetic-trained model on State Farm:
    python scripts/06_evaluate.py \
        --model results/splatcabin/best_model.pt \
        --eval-data statefarm --eval-dir data/real_datasets/statefarm

    # Compare multiple models:
    python scripts/06_evaluate.py \
        --model results/splatcabin/best_model.pt results/statefarm/best_model.pt \
        --model-names "SplatCabin (synth)" "State Farm (real)" \
        --eval-data statefarm --eval-dir data/real_datasets/statefarm
"""

import argparse
import json
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from splatcabin.data.dataset import StateFarmDataset, get_dataset
from splatcabin.downstream.evaluate import compare_models, evaluate_model
from splatcabin.downstream.model import create_dms_model
from splatcabin.utils.io import load_config, save_json
from splatcabin.utils.visualization import plot_confusion_matrix


def load_model_from_checkpoint(ckpt_path: str, device: str = "cuda"):
    """Load model from a training checkpoint."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    config = ckpt.get("config", {})
    model_cfg = config.get("downstream", {}).get("model", {})
    arch = model_cfg.get("architectures", ["resnet50"])[0]
    num_classes = model_cfg.get("num_classes", 10)

    model = create_dms_model(arch, num_classes, pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device).eval()
    return model, config


def main():
    parser = argparse.ArgumentParser(description="Evaluate DMS models")
    parser.add_argument("--model", nargs="+", required=True,
                        help="Path(s) to model checkpoint(s)")
    parser.add_argument("--model-names", nargs="+", default=None)
    parser.add_argument("--eval-data", default="statefarm")
    parser.add_argument("--eval-dir", required=True)
    parser.add_argument("--output-dir", default="results/evaluation")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    eval_dataset = get_dataset(args.eval_data, args.eval_dir, split="test")
    print(f"Evaluation dataset: {args.eval_data} ({len(eval_dataset)} samples)")

    model_names = args.model_names or [
        os.path.basename(os.path.dirname(p)) for p in args.model
    ]

    all_results = {}
    for ckpt_path, name in zip(args.model, model_names):
        print(f"\nEvaluating: {name} ({ckpt_path})")
        model, _ = load_model_from_checkpoint(ckpt_path, args.device)

        results = evaluate_model(
            model, eval_dataset,
            device=args.device, batch_size=args.batch_size,
        )
        all_results[name] = results

        # Save confusion matrix figure
        class_names = getattr(eval_dataset, "CLASS_NAMES",
                             [str(i) for i in range(10)])
        if hasattr(eval_dataset, "dataset"):
            class_names = getattr(eval_dataset.dataset, "CLASS_NAMES",
                                 [str(i) for i in range(10)])

        safe_name = name.replace(" ", "_").replace("(", "").replace(")", "")
        plot_confusion_matrix(
            results["confusion_matrix"],
            class_names,
            save_path=os.path.join(args.output_dir, f"cm_{safe_name}.png"),
        )

    compare_models(all_results, save_path=os.path.join(args.output_dir, "comparison.json"))

    full_results = {}
    for name, res in all_results.items():
        full_results[name] = {
            "accuracy": res["accuracy"],
            "f1_macro": res["f1_macro"],
            "precision_macro": res["precision_macro"],
            "recall_macro": res["recall_macro"],
            "per_class": res["per_class"],
        }
    save_json(full_results, os.path.join(args.output_dir, "full_results.json"))
    print(f"\nAll results saved to {args.output_dir}")


if __name__ == "__main__":
    main()
