"""Loss functions for imbalanced 7-class skin-lesion classification.

``CrossEntropyLoss`` with inverse-frequency class weights is the workhorse;
``FocalLoss`` additionally down-weights easy, confidently-classified examples so
training concentrates on the hard minority classes (df, vasc, mel).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Multiclass focal loss (Lin et al., 2017).

    ``loss = (1 - p_t) ** gamma * CE_t`` where ``CE_t`` is the per-sample
    cross-entropy.  Supports class ``weight`` and ``label_smoothing`` so it can
    replace weighted cross-entropy directly.
    """

    def __init__(
        self,
        gamma: float = 2.0,
        weight: torch.Tensor | None = None,
        label_smoothing: float = 0.0,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        self.gamma = gamma
        self.register_buffer("weight", weight if weight is not None else None)
        self.label_smoothing = label_smoothing
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # Compute in float32 for numerical stability under mixed precision.
        logits = logits.float()
        ce = F.cross_entropy(
            logits,
            target,
            weight=self.weight,
            reduction="none",
            label_smoothing=self.label_smoothing,
        )
        p_t = torch.exp(-ce)
        loss = (1.0 - p_t) ** self.gamma * ce
        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


def build_loss(
    name: str = "focal",
    class_weights: torch.Tensor | None = None,
    label_smoothing: float = 0.05,
    focal_gamma: float = 2.0,
) -> nn.Module:
    """Return the criterion selected by *name* (``ce``, ``weighted_ce``, ``focal``)."""
    name = (name or "ce").lower()
    if name == "ce":
        return nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    if name == "weighted_ce":
        return nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing)
    if name == "focal":
        return FocalLoss(gamma=focal_gamma, weight=class_weights, label_smoothing=label_smoothing)
    raise ValueError(f"unknown loss: {name!r}")
