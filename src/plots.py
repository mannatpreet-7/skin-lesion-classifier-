"""Plotting helpers (all saved to disk; no interactive backend)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.metrics import roc_curve, auc  # noqa: E402
from sklearn.preprocessing import label_binarize  # noqa: E402

from .data import CLASS_FULLNAMES  # noqa: E402

sns.set_theme(style="whitegrid")


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: list[str],
    out_path: str | Path,
    normalize: bool = False,
    title: str | None = None,
) -> Path:
    cm = np.asarray(cm)
    if normalize:
        fmt = ".2f"
        cm = cm.astype(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            cm = cm / cm.sum(axis=1, keepdims=True)
        cm = np.nan_to_num(cm)
    else:
        fmt = "d"
        cm = cm.astype(int)

    fig, ax = plt.subplots(figsize=(8.5, 7))
    sns.heatmap(
        cm, annot=True, fmt=fmt, cmap="Blues", cbar=True,
        xticklabels=class_names, yticklabels=class_names, ax=ax,
        annot_kws={"size": 9},
    )
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(title or ("Normalized confusion matrix" if normalize else "Confusion matrix"))
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_training_curves(history: dict, out_path: str | Path) -> Path:
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    axes[0].plot(epochs, history["train_loss"], label="train")
    axes[0].plot(epochs, history["val_loss"], label="val")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("epoch")
    axes[0].legend()

    axes[1].plot(epochs, history["train_acc"], label="train")
    axes[1].plot(epochs, history["val_acc"], label="val")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("epoch")
    axes[1].legend()

    axes[2].plot(epochs, history["val_macro_f1"], label="val macro F1")
    axes[2].plot(epochs, history["val_melanoma_recall"], label="val melanoma recall")
    axes[2].set_title("Validation quality")
    axes[2].set_xlabel("epoch")
    axes[2].set_ylim(0, 1.02)
    axes[2].legend()

    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_per_class_recall(per_class: dict, out_path: str | Path) -> Path:
    names = list(per_class.keys())
    recalls = [per_class[n]["recall"] for n in names]
    colors = ["#d62728" if n == "mel" else "#4c72b0" for n in names]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(names, recalls, color=colors)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Recall (sensitivity)")
    ax.set_title("Per-class recall — melanoma highlighted in red")
    for bar, value in zip(bars, recalls):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.01, f"{value:.2f}",
                ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_roc_curves(
    y_true: np.ndarray, y_prob: np.ndarray, class_names: list[str], out_path: str | Path
) -> Path:
    y_true = np.asarray(y_true)
    n = len(class_names)
    y_bin = label_binarize(y_true, classes=list(range(n)))

    fig, ax = plt.subplots(figsize=(8, 7))
    for i, name in enumerate(class_names):
        if y_bin[:, i].sum() == 0:
            continue
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_prob[:, i])
        ax.plot(fpr, tpr, lw=1.8, label=f"{name} (AUC={auc(fpr, tpr):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("One-vs-rest ROC curves")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_sample_images(df, out_path: str | Path, per_class: int = 5) -> Path:
    """Grid of example lesions, one row per class."""
    from PIL import Image

    classes = sorted(df["dx"].unique())
    fig, axes = plt.subplots(len(classes), per_class, figsize=(2.2 * per_class, 2.2 * len(classes)))
    axes = np.atleast_2d(axes)
    for r, cls in enumerate(classes):
        subset = df[df["dx"] == cls].head(per_class)
        for c in range(per_class):
            ax = axes[r, c]
            ax.axis("off")
            if c < len(subset):
                row = subset.iloc[c]
                ax.imshow(Image.open(row["path"]))
                if c == 0:
                    ax.set_ylabel(CLASS_FULLNAMES.get(cls, cls))
                    ax.text(-0.1, 0.5, CLASS_FULLNAMES.get(cls, cls), rotation=90,
                            transform=ax.transAxes, va="center", ha="right", fontsize=8)
    fig.suptitle("HAM10000 — one row per diagnostic class", y=1.0)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return out_path


def plot_reliability_diagram(bins: list[dict], ece: float, out_path: str | Path) -> Path:
    """Reliability diagram: confidence vs empirical accuracy per bin."""
    conf = [b["confidence"] for b in bins]
    acc = [b["accuracy"] for b in bins]
    width = 0.9 / max(len(bins), 1)

    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.bar(conf, acc, width=width, color="#4c72b0", edgecolor="white", label="accuracy")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect calibration")
    ax.set_xlabel("Predicted confidence")
    ax.set_ylabel("Empirical accuracy")
    ax.set_title(f"Reliability diagram (ECE = {ece:.3f})")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper left")
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_model_comparison(rows: list[dict], out_path: str | Path, title: str = "Baseline vs improved") -> Path:
    """Grouped bar chart comparing two models across metrics.

    ``rows`` is a list of ``{"metric": str, "baseline": float, "improved": float}``.
    """
    metrics = [r["metric"] for r in rows]
    base = [r["baseline"] for r in rows]
    impr = [r["improved"] for r in rows]
    x = np.arange(len(metrics))
    width = 0.38

    fig, ax = plt.subplots(figsize=(max(8, 1.2 * len(metrics)), 5))
    b1 = ax.bar(x - width / 2, base, width, label="baseline", color="#8c8c8c")
    b2 = ax.bar(x + width / 2, impr, width, label="improved", color="#4c72b0")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, rotation=30, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("score")
    ax.set_title(title)
    ax.legend()
    for bars in (b1, b2):
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
