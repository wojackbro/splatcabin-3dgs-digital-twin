#!/usr/bin/env python3
"""Train DMS classifier on synthetic and/or real data.

Usage:
    # Train on SplatCabin synthetic data:
    python scripts/05_train_dms.py --train-data splatcabin --train-dir data/synthetic

    # Train on State Farm real data:
    python scripts/05_train_dms.py --train-data statefarm --train-dir data/real_datasets/statefarm

    # Train on mixed (synthetic + real):
    python scripts/05_train_dms.py --train-data splatcabin --train-dir data/synthetic \
        --extra-train-data statefarm --extra-train-dir data/real_datasets/statefarm
"""

import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from torch.utils.data import ConcatDataset

from splatcabin.data.dataset import get_dataset
from splatcabin.downstream.train import DMSTrainer
from splatcabin.utils.io import load_config


def main():
    parser = argparse.ArgumentParser(description="Train DMS classifier")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--train-data", required=True,
                        choices=["splatcabin", "statefarm", "nthu_ddd"])
    parser.add_argument("--train-dir", required=True)
    parser.add_argument("--val-data", default=None)
    parser.add_argument("--val-dir", default=None)
    parser.add_argument("--extra-train-data", default=None,
                        help="Additional training dataset for mixed training")
    parser.add_argument("--extra-train-dir", default=None)
    parser.add_argument("--arch", default=None,
                        help="Override model architecture")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-samples", type=int, default=None,
                        help="Limit training samples (for ablations)")
    args = parser.parse_args()

    config = load_config(args.config)

    if args.arch:
        config["downstream"]["model"]["architectures"] = [args.arch]
    if args.epochs:
        config["downstream"]["training"]["epochs"] = args.epochs

    train_dataset = get_dataset(
        args.train_data, args.train_dir, split="train",
        max_samples=args.max_samples if args.train_data == "splatcabin" else None,
    )
    print(f"Training dataset: {args.train_data} ({len(train_dataset)} samples)")

    if args.extra_train_data and args.extra_train_dir:
        extra = get_dataset(args.extra_train_data, args.extra_train_dir, split="train")
        train_dataset = ConcatDataset([train_dataset, extra])
        print(f"  + {args.extra_train_data} ({len(extra)} samples)")
        print(f"  = Total: {len(train_dataset)} samples")

    val_dataset = None
    if args.val_data and args.val_dir:
        val_dataset = get_dataset(args.val_data, args.val_dir, split="val")
    elif args.train_data == "splatcabin":
        try:
            val_dataset = get_dataset("splatcabin", args.train_dir, split="val")
        except FileNotFoundError:
            pass
    elif args.train_data == "statefarm":
        val_dataset = get_dataset("statefarm", args.train_dir, split="val")

    if val_dataset:
        print(f"Validation dataset: {len(val_dataset)} samples")

    run_name = f"{args.train_data}"
    if args.extra_train_data:
        run_name += f"+{args.extra_train_data}"
    if args.max_samples:
        run_name += f"_n{args.max_samples}"
    output_dir = os.path.join(args.output_dir, run_name)

    trainer = DMSTrainer(
        config=config,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        device=args.device,
        output_dir=output_dir,
    )

    history = trainer.train(args.epochs)
    print(f"\nTraining complete. Best val acc: {trainer.best_val_acc:.2f}%")
    print(f"Outputs saved to: {output_dir}")


if __name__ == "__main__":
    main()
