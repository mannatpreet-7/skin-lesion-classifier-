"""Evaluation metrics, with an explicit focus on melanoma recall."""
from __future__ import annotations

import warnings

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
    top_k_accuracy_score,
)

from .data import CLASSES, MELANOMA
from .calibration import expected_calibration_error

# sklearn 1.10 emits a FutureWarning about an implicit `average` default; the
# metrics below always pass `average` explicitly, so silence just that message.
warnings.filterwarnings("ignore", message="The default value of `average` will change")

MEL_IDX = CLASSES.index(MELANOMA)


def compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    class_names: list[str] | None = None,
) -> dict:
    """Full metric bundle from true labels and softmax probabilities.

    Includes accuracy, macro/weighted F1, balanced accuracy, per-class
    precision/recall/F1, one-vs-rest macro ROC-AUC, top-3 accuracy and the
    confusion matrix.  The melanoma recall is surfaced separately because it is
    the clinically important figure of merit.
    """
    class_names = class_names or CLASSES
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    y_pred = y_prob.argmax(axis=1)

    p, r, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(class_names))), zero_division=0
    )
    per_class = {
        name: {
            "precision": float(p[i]),
            "recall": float(r[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }
        for i, name in enumerate(class_names)
    }

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "macro_recall": float(np.mean(r)),
        "melanoma_recall": float(r[MEL_IDX]),
        "melanoma_precision": float(p[MEL_IDX]),
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=list(range(len(class_names)))
        ).tolist(),
    }

    try:
        present = [i for i in range(len(class_names)) if (y_true == i).any()]
        metrics["macro_roc_auc_ovr"] = float(
            roc_auc_score(
                y_true, y_prob, multi_class="ovr", average="macro", labels=present
            )
        )
    except ValueError:
        metrics["macro_roc_auc_ovr"] = float("nan")

    per_class_auc: dict[str, float] = {}
    for i, name in enumerate(class_names):
        if (y_true == i).any() and (y_true != i).any():
            per_class_auc[name] = float(
                roc_auc_score((y_true == i).astype(int), y_prob[:, i])
            )
        else:
            per_class_auc[name] = float("nan")
    metrics["per_class_roc_auc"] = per_class_auc

    ece, bins = expected_calibration_error(y_prob, y_true)
    metrics["ece"] = ece
    metrics["reliability_bins"] = bins

    try:
        metrics["top3_accuracy"] = float(
            top_k_accuracy_score(y_true, y_prob, k=3, labels=list(range(len(class_names))))
        )
    except ValueError:
        metrics["top3_accuracy"] = float("nan")

    return metrics


def alert_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict:
    """Melanoma alert statistics for a *fixed* threshold.

    A case is flagged as melanoma when ``p(melanoma) >= threshold`` (overriding
    the arg-max). Reported on whatever split is passed in — in this project the
    threshold is chosen on validation and this is called on the test set.
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    y_pred = y_prob.argmax(axis=1).copy()
    y_pred[y_prob[:, MEL_IDX] >= threshold] = MEL_IDX
    tp = int(((y_pred == MEL_IDX) & (y_true == MEL_IDX)).sum())
    fp = int(((y_pred == MEL_IDX) & (y_true != MEL_IDX)).sum())
    fn = int(((y_pred != MEL_IDX) & (y_true == MEL_IDX)).sum())
    tn = int(((y_pred != MEL_IDX) & (y_true != MEL_IDX)).sum())
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    return {
        "threshold": float(threshold),
        "melanoma_recall": recall,
        "melanoma_precision": precision,
        "melanoma_specificity": specificity,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def tune_melanoma_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    target_recall: float = 0.90,
    grid: np.ndarray | None = None,
) -> dict:
    """Pick a melanoma decision threshold that reaches *target_recall*.

    Instead of trusting the plain arg-max, we flag a case as melanoma whenever
    ``p(melanoma) >= t``.  We choose the smallest such ``t`` that achieves the
    target recall while keeping precision as high as possible.  Returns the
    chosen threshold and the resulting melanoma precision/recall.
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    y_pred_base = y_prob.argmax(axis=1)
    mel_prob = y_prob[:, MEL_IDX]
    if grid is None:
        grid = np.unique(np.round(np.linspace(0.0, 0.99, 100), 4))

    best = {"threshold": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0,
            "specificity": 0.0, "tp": 0, "fp": 0, "fn": 0, "tn": 0}
    for t in grid:
        y_pred = y_pred_base.copy()
        y_pred[mel_prob >= t] = MEL_IDX
        tp = int(((y_pred == MEL_IDX) & (y_true == MEL_IDX)).sum())
        fp = int(((y_pred == MEL_IDX) & (y_true != MEL_IDX)).sum())
        fn = int(((y_pred != MEL_IDX) & (y_true == MEL_IDX)).sum())
        tn = int(((y_pred != MEL_IDX) & (y_true != MEL_IDX)).sum())
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        specificity = tn / (tn + fp) if (tn + fp) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        if recall >= target_recall:
            cand = {"threshold": float(t), "precision": precision, "recall": recall,
                    "f1": f1, "specificity": specificity, "tp": tp, "fp": fp, "fn": fn, "tn": tn}
            # Prefer the highest precision among thresholds meeting the target.
            if cand["precision"] > best["precision"] or best["precision"] == 0.0:
                best = cand
    return best
