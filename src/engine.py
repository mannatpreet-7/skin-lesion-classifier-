"""Training and inference loops (mixed precision aware)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def _autocast(device: torch.device):
    return torch.autocast(device_type=device.type, enabled=device.type == "cuda")


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: torch.amp.GradScaler | None = None,
    scheduler=None,
    grad_clip: float = 1.0,
) -> dict:
    """Run one training epoch; returns mean loss and train accuracy."""
    model.train()
    running_loss, correct, seen = 0.0, 0, 0
    use_amp = scaler is not None and scaler.is_enabled()
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            outputs = model(images)
            loss = criterion(outputs, targets)

        if scaler is not None and scaler.is_enabled():
            scaler.scale(loss).backward()
            if grad_clip:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        if scheduler is not None:
            scheduler.step()

        bs = targets.size(0)
        running_loss += loss.item() * bs
        correct += (outputs.argmax(1) == targets).sum().item()
        seen += bs

    return {"loss": running_loss / max(seen, 1), "accuracy": correct / max(seen, 1)}


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    criterion: nn.Module | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return ``(y_true, y_prob, loss)`` for a dataloader."""
    model.eval()
    probs, labels = [], []
    total_loss, seen = 0.0, 0
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        # Inference runs in fp32 on purpose: AMP in eval mode can emit
        # non-finite logits on some GPUs, and it buys nothing at eval time.
        outputs = model(images)
        if not torch.isfinite(outputs).all():
            raise RuntimeError("model produced non-finite logits during evaluation")
        loss = criterion(outputs, targets) if criterion is not None else None
        probs.append(torch.softmax(outputs.float(), dim=1).cpu().numpy())
        labels.append(targets.cpu().numpy())
        if loss is not None:
            total_loss += loss.item() * targets.size(0)
        seen += targets.size(0)
    y_prob = np.concatenate(probs)
    y_true = np.concatenate(labels)
    mean_loss = total_loss / max(seen, 1) if criterion is not None else float("nan")
    return y_true, y_prob, mean_loss


@torch.no_grad()
def evaluate_logits(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> tuple[np.ndarray, torch.Tensor]:
    """Return ``(y_true, logits)`` — needed to fit probability calibration."""
    model.eval()
    logits, labels = [], []
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        out = model(images)
        if not torch.isfinite(out).all():
            raise RuntimeError("model produced non-finite logits during evaluation")
        logits.append(out.float().cpu())
        labels.append(targets.numpy())
    return np.concatenate(labels), torch.cat(logits, dim=0)


def _tta_views(images: torch.Tensor):
    """Eight views: 4 rotations x {no flip, horizontal flip}."""
    for k in range(4):
        rotated = torch.rot90(images, k, dims=(2, 3))
        yield rotated
        yield torch.flip(rotated, dims=(3,))


@torch.no_grad()
def evaluate_tta(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> tuple[np.ndarray, torch.Tensor]:
    """Flip/rotation test-time augmentation.

    Returns ``(y_true, mean_logits)`` — logits are averaged across the 8 views so
    downstream temperature calibration stays consistent.
    """
    model.eval()
    logits, labels = [], []
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        acc = None
        n_views = 0
        for view in _tta_views(images):
            out = model(view).float()
            if not torch.isfinite(out).all():
                raise RuntimeError("model produced non-finite logits during TTA")
            acc = out if acc is None else acc + out
            n_views += 1
        logits.append((acc / n_views).cpu())
        labels.append(targets.numpy())
    return np.concatenate(labels), torch.cat(logits, dim=0)


def make_grad_scaler(device: torch.device) -> torch.amp.GradScaler:
    return torch.amp.GradScaler(device.type, enabled=device.type == "cuda")

def pick_device(prefer_cuda: bool = True) -> torch.device:
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def seed_everything(seed: int = 42) -> None:
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # NOTE: cudnn.benchmark autotuning has produced non-finite logits on this
    # GPU/driver combination, so we keep it off for numerical stability.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = False
