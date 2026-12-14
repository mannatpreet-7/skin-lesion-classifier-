"""Model factory: pretrained CNNs adapted to the 7 HAM10000 classes."""
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models


def _replace_head(model: nn.Module, arch: str, num_classes: int) -> nn.Module:
    if arch.startswith("resnet"):
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
    elif arch.startswith("efficientnet"):
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
    elif arch.startswith("densenet"):
        in_features = model.classifier.in_features
        model.classifier = nn.Linear(in_features, num_classes)
    else:
        raise ValueError(f"unsupported architecture: {arch}")
    return model


def build_model(
    arch: str = "resnet18",
    num_classes: int = 7,
    pretrained: bool = True,
    freeze_backbone: bool = False,
) -> nn.Module:
    """Build a pretrained CNN with a fresh classification head.

    ``freeze_backbone=True`` trains only the new head (useful as a warm-up
    phase before unfreezing for full fine-tuning).
    """
    if arch == "resnet18":
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.resnet18(weights=weights)
    elif arch == "resnet50":
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        model = models.resnet50(weights=weights)
    elif arch == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.efficientnet_b0(weights=weights)
    else:
        raise ValueError(f"unsupported architecture: {arch}")

    model = _replace_head(model, arch, num_classes)

    if freeze_backbone:
        for name, param in model.named_parameters():
            if not name.startswith(("fc.", "classifier.")):
                param.requires_grad = False
    return model


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """Return (total, trainable) parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def unfreeze_all(model: nn.Module) -> None:
    for param in model.parameters():
        param.requires_grad = True


def build_optimizer(
    model: nn.Module,
    lr_backbone: float = 1e-4,
    lr_head: float = 1e-3,
    weight_decay: float = 1e-4,
) -> torch.optim.Optimizer:
    """Discriminative learning rates: a lower LR for the pretrained backbone."""
    head_params, backbone_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        (head_params if name.startswith(("fc.", "classifier.")) else backbone_params).append(param)
    groups = [{"params": head_params, "lr": lr_head}]
    if backbone_params:
        groups.append({"params": backbone_params, "lr": lr_backbone})
    return torch.optim.AdamW(groups, weight_decay=weight_decay)
