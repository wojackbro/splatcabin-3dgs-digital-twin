"""Training loop for DMS classifier models.

Supports training on synthetic data, real data, or mixed datasets
with TensorBoard logging and checkpoint saving.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from splatcabin.downstream.model import (
    create_dms_model,
    freeze_backbone,
    get_model_info,
    unfreeze_all,
)


class DMSTrainer:
    """Trainer for driver monitoring system classifiers."""

    def __init__(
        self,
        config: dict,
        train_dataset: Dataset,
        val_dataset: Optional[Dataset] = None,
        device: str = "cuda",
        output_dir: str = "results",
    ):
        self.config = config
        cfg = config.get("downstream", config)
        self.train_cfg = cfg.get("training", {})
        self.model_cfg = cfg.get("model", {})
        self.device = device
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        arch = self.model_cfg.get("architectures", ["resnet50"])[0]
        num_classes = self.model_cfg.get("num_classes", 10)
        pretrained = self.model_cfg.get("pretrained", True)

        self.model = create_dms_model(arch, num_classes, pretrained).to(device)
        self.arch = arch
        print(f"Model: {arch}, {get_model_info(self.model)}")

        batch_size = self.train_cfg.get("batch_size", 32)
        num_workers = self.train_cfg.get("num_workers", 4)

        self.train_loader = DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True,
            num_workers=num_workers, pin_memory=True, drop_last=True,
        )
        self.val_loader = None
        if val_dataset:
            self.val_loader = DataLoader(
                val_dataset, batch_size=batch_size, shuffle=False,
                num_workers=num_workers, pin_memory=True,
            )

        lr = self.train_cfg.get("lr", 1e-4)
        weight_decay = self.train_cfg.get("weight_decay", 1e-4)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=lr, weight_decay=weight_decay,
        )
        self.criterion = nn.CrossEntropyLoss()
        self.scaler = torch.amp.GradScaler("cuda")

        epochs = self.train_cfg.get("epochs", 50)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=epochs,
        )

        self.writer = None
        try:
            from torch.utils.tensorboard import SummaryWriter
            self.writer = SummaryWriter(log_dir=str(self.output_dir / "logs"))
        except ImportError:
            pass

        self.best_val_acc = 0.0
        self.history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    def train(self, epochs: Optional[int] = None) -> dict:
        """Run the full training loop.

        Returns training history.
        """
        epochs = epochs or self.train_cfg.get("epochs", 50)
        freeze_epochs = self.model_cfg.get("freeze_backbone_epochs", 5)

        if freeze_epochs > 0:
            print(f"Freezing backbone for first {freeze_epochs} epochs")
            freeze_backbone(self.model, self.arch)

        for epoch in range(epochs):
            if epoch == freeze_epochs and freeze_epochs > 0:
                print("Unfreezing all parameters for full fine-tuning")
                unfreeze_all(self.model)
                for g in self.optimizer.param_groups:
                    g["lr"] = self.train_cfg.get("lr", 1e-4) * 0.1

            train_metrics = self._train_epoch(epoch)
            self.history["train_loss"].append(train_metrics["loss"])
            self.history["train_acc"].append(train_metrics["accuracy"])

            val_metrics = {"loss": 0, "accuracy": 0}
            if self.val_loader:
                val_metrics = self._validate(epoch)
                self.history["val_loss"].append(val_metrics["loss"])
                self.history["val_acc"].append(val_metrics["accuracy"])

                if val_metrics["accuracy"] > self.best_val_acc:
                    self.best_val_acc = val_metrics["accuracy"]
                    self._save_checkpoint(epoch, is_best=True)

            self.scheduler.step()

            print(
                f"Epoch {epoch + 1}/{epochs} | "
                f"Train Loss: {train_metrics['loss']:.4f} Acc: {train_metrics['accuracy']:.2f}% | "
                f"Val Loss: {val_metrics['loss']:.4f} Acc: {val_metrics['accuracy']:.2f}%"
            )

        self._save_checkpoint(epochs - 1, is_best=False)

        if self.writer:
            self.writer.close()

        return self.history

    def _train_epoch(self, epoch: int) -> dict:
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0

        pbar = tqdm(self.train_loader, desc=f"Train Epoch {epoch + 1}", leave=False)
        for batch in pbar:
            images = batch["image"].to(self.device)
            labels = batch["label"].to(self.device)

            with torch.amp.autocast("cuda"):
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)

            self.optimizer.zero_grad()
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()

            total_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            correct += predicted.eq(labels).sum().item()
            total += images.size(0)

            pbar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{100.0 * correct / total:.1f}%")

        avg_loss = total_loss / total
        accuracy = 100.0 * correct / total

        if self.writer:
            self.writer.add_scalar("Loss/train", avg_loss, epoch)
            self.writer.add_scalar("Accuracy/train", accuracy, epoch)

        return {"loss": avg_loss, "accuracy": accuracy}

    @torch.no_grad()
    def _validate(self, epoch: int) -> dict:
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0

        for batch in self.val_loader:
            images = batch["image"].to(self.device)
            labels = batch["label"].to(self.device)

            outputs = self.model(images)
            loss = self.criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            correct += predicted.eq(labels).sum().item()
            total += images.size(0)

        avg_loss = total_loss / total
        accuracy = 100.0 * correct / total

        if self.writer:
            self.writer.add_scalar("Loss/val", avg_loss, epoch)
            self.writer.add_scalar("Accuracy/val", accuracy, epoch)

        return {"loss": avg_loss, "accuracy": accuracy}

    def _save_checkpoint(self, epoch: int, is_best: bool = False) -> None:
        ckpt = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "best_val_acc": self.best_val_acc,
            "config": self.config,
        }
        name = "best_model.pt" if is_best else "last_model.pt"
        torch.save(ckpt, self.output_dir / name)
