"""Probability calibration (temperature scaling) and uncertainty measures.

Neural networks are typically over-confident.  Temperature scaling fits a single
scalar ``T > 0`` on the *validation* set so that ``softmax(logits / T)`` matches
observed accuracy, without changing the arg-max prediction.  We also provide
Expected Calibration Error (ECE) and a simple predictive-entropy uncertainty.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def fit_temperature(logits: torch.Tensor, labels: torch.Tensor, max_iter: int = 200) -> float:
    """Fit a temperature on validation logits by minimising NLL."""
    logits = torch.as_tensor(logits, dtype=torch.float32)
    labels = torch.as_tensor(labels, dtype=torch.long)
    log_T = torch.zeros(1, requires_grad=True)  # optimise log T for positivity
    optimizer = torch.optim.LBFGS([log_T], lr=0.1, max_iter=max_iter)

    def closure():
        optimizer.zero_grad()
        loss = F.cross_entropy(logits / log_T.exp(), labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    temperature = float(log_T.exp().item())
    # Guard against degenerate values; T=1 means "uncalibrated".
    return float(np.clip(temperature, 0.05, 20.0))


def apply_temperature(probs_or_logits: torch.Tensor, temperature: float, from_logits: bool = True) -> np.ndarray:
    """Scale logits by *temperature* and return softmax probabilities."""
    x = torch.as_tensor(probs_or_logits, dtype=torch.float32)
    if from_logits:
        return torch.softmax(x / max(temperature, 1e-6), dim=1).numpy()
    logits = torch.log(x.clamp_min(1e-12))
    return torch.softmax(logits / max(temperature, 1e-6), dim=1).numpy()


def expected_calibration_error(
    probs: np.ndarray, labels: np.ndarray, n_bins: int = 15
) -> tuple[float, list[dict]]:
    """Top-1 ECE and per-bin reliability data.

    Returns ``(ece, bins)`` where each bin has ``confidence``, ``accuracy`` and
    ``count`` (for reliability diagrams).
    """
    probs = np.asarray(probs)
    labels = np.asarray(labels)
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    correct = (predictions == labels).astype(float)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins: list[dict] = []
    n = len(labels)
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (confidences > lo) & (confidences <= hi)
        count = int(mask.sum())
        if count == 0:
            bins.append({"lo": float(lo), "hi": float(hi), "confidence": 0.0,
                         "accuracy": 0.0, "count": 0})
            continue
        avg_conf = float(confidences[mask].mean())
        avg_acc = float(correct[mask].mean())
        ece += (count / n) * abs(avg_acc - avg_conf)
        bins.append({"lo": float(lo), "hi": float(hi), "confidence": avg_conf,
                     "accuracy": avg_acc, "count": count})
    return float(ece), bins


def predictive_entropy(probs: np.ndarray) -> np.ndarray:
    """Shannon entropy (nats) of each row of probabilities."""
    probs = np.asarray(probs)
    return -np.sum(probs * np.log(np.clip(probs, 1e-12, None)), axis=1)


def uncertainty_flag(
    probs: np.ndarray,
    max_prob_threshold: float = 0.55,
    entropy_threshold: float = 1.2,
) -> dict:
    """Decide whether a single prediction is 'uncertain' (low confidence/high entropy).

    ``ln(7) ≈ 1.95`` is the entropy of a uniform 7-class distribution.
    """
    probs = np.asarray(probs).reshape(1, -1)
    top = float(probs.max())
    entropy = float(predictive_entropy(probs)[0])
    uncertain = (top < max_prob_threshold) or (entropy > entropy_threshold)
    if top < max_prob_threshold and entropy > entropy_threshold:
        reason = "low confidence and high entropy"
    elif top < max_prob_threshold:
        reason = f"top probability {top:.0%} is below {max_prob_threshold:.0%}"
    elif entropy > entropy_threshold:
        reason = f"prediction is spread across classes (entropy {entropy:.2f})"
    else:
        reason = "confident prediction"
    return {"uncertain": bool(uncertain), "top_probability": top,
            "entropy": entropy, "reason": reason}
