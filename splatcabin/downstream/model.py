"""DMS classifier models for driver monitoring.

Provides ResNet-50 and ViT-Small classifiers via the timm library,
with configurable number of classes and optional backbone freezing.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


def create_dms_model(
    arch: str = "resnet50",
    num_classes: int = 10,
    pretrained: bool = True,
) -> nn.Module:
    """Create a DMS classifier model.

    Args:
        arch: Architecture name (timm model name).
            Common choices: 'resnet50', 'vit_small_patch16_224'
        num_classes: Number of output classes.
        pretrained: Use ImageNet pretrained weights.

    Returns:
        PyTorch model ready for training.
    """
    try:
        import timm
    except ImportError:
        raise ImportError("timm not installed. Run: pip install timm")

    model = timm.create_model(arch, pretrained=pretrained, num_classes=num_classes)
    return model


def freeze_backbone(model: nn.Module, arch: str = "resnet50") -> None:
    """Freeze all parameters except the classification head.

    Useful for initial training epochs to prevent catastrophic forgetting
    of pretrained features.
    """
    for param in model.parameters():
        param.requires_grad = False

    if hasattr(model, "fc"):
        for param in model.fc.parameters():
            param.requires_grad = True
    elif hasattr(model, "head"):
        for param in model.head.parameters():
            param.requires_grad = True
    elif hasattr(model, "classifier"):
        for param in model.classifier.parameters():
            param.requires_grad = True


def unfreeze_all(model: nn.Module) -> None:
    """Unfreeze all model parameters for full fine-tuning."""
    for param in model.parameters():
        param.requires_grad = True


def get_model_info(model: nn.Module) -> dict:
    """Get model parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total_params": total,
        "trainable_params": trainable,
        "frozen_params": total - trainable,
    }
