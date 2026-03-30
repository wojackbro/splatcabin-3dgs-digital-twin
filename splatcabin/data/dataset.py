"""PyTorch Dataset classes for SplatCabin synthetic data and real DMS datasets.

Supports:
- SplatCabin generated synthetic data (from pipeline.py output)
- State Farm Distracted Driver Detection (Kaggle)
- NTHU-DDD drowsiness dataset
- DMD driver monitoring dataset
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Callable, Optional

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

from splatcabin.utils.transforms import get_eval_transforms, get_train_transforms


class SplatCabinDataset(Dataset):
    """Dataset for SplatCabin-generated synthetic driver monitoring images."""

    def __init__(
        self,
        root_dir: str | Path,
        split: str = "train",
        transform: Optional[Callable] = None,
        max_samples: Optional[int] = None,
    ):
        self.root_dir = Path(root_dir)
        self.split = split
        self.transform = transform or (
            get_train_transforms() if split == "train" else get_eval_transforms()
        )

        ann_path = self.root_dir / f"{split}.json"
        if not ann_path.exists():
            raise FileNotFoundError(
                f"Annotation file not found: {ann_path}\n"
                "Run the generation pipeline first (scripts/04_generate_dataset.py)"
            )

        with open(ann_path) as f:
            self.annotations = json.load(f)

        if max_samples is not None:
            self.annotations = self.annotations[:max_samples]

    def __len__(self) -> int:
        return len(self.annotations)

    def __getitem__(self, idx: int) -> dict:
        ann = self.annotations[idx]
        img_path = self.root_dir / ann["image_path"]
        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return {
            "image": image,
            "label": ann["action_class"],
            "action_name": ann["action_name"],
            "pose_name": ann["pose_name"],
        }


class StateFarmDataset(Dataset):
    """State Farm Distracted Driver Detection dataset (Kaggle).

    Expected directory structure:
        root_dir/
            train/
                c0/  (safe driving)
                c1/  (texting - right)
                c2/  (talking on the phone - right)
                ...
                c9/  (talking to passenger)
            test/
                img_*.jpg
    """

    CLASS_NAMES = [
        "safe_driving",        # c0
        "texting_right",       # c1
        "talking_phone_right", # c2
        "texting_left",        # c3
        "talking_phone_left",  # c4
        "operating_radio",     # c5
        "drinking",            # c6
        "reaching_behind",     # c7
        "hair_makeup",         # c8
        "talking_passenger",   # c9
    ]

    def __init__(
        self,
        root_dir: str | Path,
        split: str = "train",
        transform: Optional[Callable] = None,
        val_ratio: float = 0.1,
        seed: int = 42,
    ):
        self.root_dir = Path(root_dir)
        self.transform = transform or (
            get_train_transforms() if split == "train" else get_eval_transforms()
        )

        train_dir = self.root_dir / "train"
        if not train_dir.exists():
            raise FileNotFoundError(
                f"State Farm dataset not found at {train_dir}\n"
                "Download from: https://www.kaggle.com/c/state-farm-distracted-driver-detection"
            )

        all_samples = []
        for class_idx in range(10):
            class_dir = train_dir / f"c{class_idx}"
            if class_dir.exists():
                for img_name in sorted(os.listdir(class_dir)):
                    if img_name.endswith((".jpg", ".png")):
                        all_samples.append((str(class_dir / img_name), class_idx))

        rng = np.random.RandomState(seed)
        indices = rng.permutation(len(all_samples))
        n_val = int(len(all_samples) * val_ratio)

        if split == "train":
            selected = indices[n_val:]
        elif split in ("val", "test"):
            selected = indices[:n_val]
        else:
            selected = indices

        self.samples = [all_samples[i] for i in selected]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return {
            "image": image,
            "label": label,
            "action_name": self.CLASS_NAMES[label],
        }


class NTHUDDDDataset(Dataset):
    """NTHU Driver Drowsiness Detection dataset.

    Binary classification: alert (0) vs drowsy (1).

    Expected directory structure varies; this handles a common layout:
        root_dir/
            Training/
                <subject_id>/
                    glasses/  noglasses/  sunglasses/  ...
            Testing/
                ...
    """

    def __init__(
        self,
        root_dir: str | Path,
        split: str = "train",
        transform: Optional[Callable] = None,
    ):
        self.root_dir = Path(root_dir)
        self.transform = transform or (
            get_train_transforms() if split == "train" else get_eval_transforms()
        )

        if split == "train":
            base = self.root_dir / "Training"
        else:
            base = self.root_dir / "Testing"

        if not base.exists():
            raise FileNotFoundError(
                f"NTHU-DDD dataset not found at {base}\n"
                "Download from: https://cv.cs.nthu.edu.tw/php/callforpaper/datasets/DDD/"
            )

        self.samples = []
        for path in sorted(base.rglob("*.avi")) + sorted(base.rglob("*.mp4")):
            # Label extraction from directory name
            parent = path.parent.name.lower()
            if "drowsy" in parent or "sleepy" in parent:
                label = 1
            else:
                label = 0
            self.samples.append((str(path), label))

        # Also handle frame-extracted directories
        for path in sorted(base.rglob("*.jpg")) + sorted(base.rglob("*.png")):
            parent = path.parent.name.lower()
            if "drowsy" in parent or "sleepy" in parent:
                label = 1
            else:
                label = 0
            self.samples.append((str(path), label))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return {
            "image": image,
            "label": label,
            "action_name": "drowsy" if label == 1 else "alert",
        }


class DMDDataset(Dataset):
    """Driver Monitoring Dataset (Vicomtech).

    Handles the DMD multi-camera format with face/body/hands streams.

    Expected structure:
        root_dir/
            rgb/face/
            rgb/body/
            annotations/
    """

    def __init__(
        self,
        root_dir: str | Path,
        camera: str = "face",
        split: str = "train",
        transform: Optional[Callable] = None,
    ):
        self.root_dir = Path(root_dir)
        self.camera = camera
        self.transform = transform or (
            get_train_transforms() if split == "train" else get_eval_transforms()
        )

        img_dir = self.root_dir / "rgb" / camera
        if not img_dir.exists():
            raise FileNotFoundError(
                f"DMD dataset not found at {img_dir}\n"
                "Download from: https://dmd.vicomtech.org/"
            )

        self.samples = []
        for img_path in sorted(img_dir.rglob("*.jpg")) + sorted(img_dir.rglob("*.png")):
            self.samples.append(str(img_path))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        img_path = self.samples[idx]
        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return {
            "image": image,
            "label": 0,
            "path": img_path,
        }


def get_dataset(
    name: str,
    root_dir: str | Path,
    split: str = "train",
    transform: Optional[Callable] = None,
    **kwargs,
) -> Dataset:
    """Factory function to create a dataset by name."""
    datasets = {
        "splatcabin": SplatCabinDataset,
        "statefarm": StateFarmDataset,
        "nthu_ddd": NTHUDDDDataset,
        "dmd": DMDDataset,
    }
    if name not in datasets:
        raise ValueError(f"Unknown dataset: {name}. Available: {list(datasets.keys())}")
    return datasets[name](root_dir, split=split, transform=transform, **kwargs)
