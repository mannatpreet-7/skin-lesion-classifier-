"""Grad-CAM explanations (Selvaraju et al., 2017).

Produces a coarse localisation map showing which regions of the input most
influenced the predicted class.  Implemented with forward/backward hooks so it
works for any torchvision CNN without extra dependencies.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


def get_target_layer(model: nn.Module, arch: str) -> nn.Module:
    """Pick the last convolutional block for Grad-CAM."""
    if arch.startswith("resnet"):
        return model.layer4[-1]
    if arch.startswith("efficientnet"):
        return model.features[-1]
    if arch.startswith("densenet"):
        return model.features[-1]
    raise ValueError(f"no Grad-CAM target layer known for {arch!r}")


class GradCAM:
    """Grad-CAM for a single image (batch size 1)."""

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        self._handles = [
            target_layer.register_forward_hook(self._save_activation),
            target_layer.register_full_backward_hook(self._save_gradient),
        ]

    def _save_activation(self, _module, _inp, output):
        self.activations = output.detach()

    def _save_gradient(self, _module, _grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    def close(self) -> None:
        for h in self._handles:
            h.remove()

    def __call__(self, image: torch.Tensor, class_idx: int | None = None):
        """Return ``(cam, class_idx)`` where ``cam`` is a HxW array in [0, 1]."""
        self.model.zero_grad(set_to_none=True)
        logits = self.model(image)
        if class_idx is None:
            class_idx = int(logits.argmax(dim=1).item())

        score = logits[0, class_idx]
        score.backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)          # GAP over gradients
        cam = (weights * self.activations).sum(dim=1, keepdim=True)      # weighted sum
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=image.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam[0, 0].detach().cpu().numpy()
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        return cam, int(class_idx)


def overlay_heatmap(pil_image: Image.Image, cam: np.ndarray, alpha: float = 0.45) -> Image.Image:
    """Blend a Grad-CAM heatmap over the (resized) input image."""
    from matplotlib import colormaps

    base = pil_image.convert("RGB")
    cam_img = Image.fromarray((cam * 255).astype(np.uint8)).resize(base.size, Image.BILINEAR)
    cam_arr = np.asarray(cam_img).astype(np.float32) / 255.0

    colored = (colormaps["jet"](cam_arr)[:, :, :3] * 255).astype(np.uint8)
    base_arr = np.asarray(base).astype(np.float32)
    blended = (1 - alpha) * base_arr + alpha * colored
    return Image.fromarray(blended.clip(0, 255).astype(np.uint8))
