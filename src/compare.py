"""Compare the baseline and improved models on the *same* held-out test set.

Both models are re-scored with the identical :func:`src.metrics.compute_metrics`
on their saved test probabilities, so the comparison is apples-to-apples.

    python -m src.compare
    python -m src.compare --improved outputs/runs/efficientnet_b0
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .data import CLASSES
from .metrics import compute_metrics
from .plots import plot_model_comparison

BASELINE_DIR = Path("outputs/baseline_resnet18")
FIGURED_METRICS = ["accuracy", "balanced_accuracy", "macro_f1",
                   "macro_roc_auc_ovr", "top3_accuracy",
                   "melanoma_recall", "melanoma_precision"]


def _load_probs(run_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    probs = np.load(run_dir / "test_probs.npy")
    labels = np.load(run_dir / "test_labels.npy")
    return probs, labels


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", default=str(BASELINE_DIR))
    ap.add_argument("--improved", default="outputs/runs/resnet18")
    ap.add_argument("--out-dir", default="outputs")
    args = ap.parse_args()

    base_dir, impr_dir = Path(args.baseline), Path(args.improved)
    base_probs, base_labels = _load_probs(base_dir)
    impr_probs, impr_labels = _load_probs(impr_dir)

    if not np.array_equal(base_labels, impr_labels):
        raise SystemExit("Baseline and improved test label vectors differ — not comparable!")
    y = base_labels

    base = compute_metrics(y, base_probs)
    impr = compute_metrics(y, impr_probs)

    print(f"Same test set: {len(y)} images, labels identical\n")
    header = f"{'metric':<22}{'baseline':>10}{'improved':>10}{'delta':>10}"
    print(header)
    print("-" * len(header))
    rows = []
    for key in FIGURED_METRICS:
        b, i = base.get(key), impr.get(key)
        delta = (i - b) if (b is not None and i is not None) else float("nan")
        rows.append({"metric": key, "baseline": b, "improved": i, "delta": delta})
        print(f"{key:<22}{b:>10.4f}{i:>10.4f}{delta:>+10.4f}")

    ece_base, ece_impr = base.get("ece"), impr.get("ece")
    print(f"\n{'ECE (calibration)':<22}{ece_base:>10.4f}{ece_impr:>10.4f}"
          f"{ece_impr - ece_base:>+10.4f}")

    print("\nPer-class recall:")
    print(f"{'class':<8}{'baseline':>10}{'improved':>10}{'delta':>10}")
    per_class_rows = []
    for c in CLASSES:
        b = base["per_class"][c]["recall"]
        i = impr["per_class"][c]["recall"]
        per_class_rows.append({"class": c, "baseline": b, "improved": i, "delta": i - b})
        print(f"{c:<8}{b:>10.4f}{i:>10.4f}{i - b:>+10.4f}")

    print("\nPer-class ROC-AUC:")
    for c in CLASSES:
        b = base["per_class_roc_auc"].get(c)
        i = impr["per_class_roc_auc"].get(c)
        print(f"{c:<8}{b:>10.4f}{i:>10.4f}{i - b:>+10.4f}")

    out_dir = Path(args.out_dir)
    summary = {
        "n_test_images": int(len(y)),
        "baseline": {"run": str(base_dir), **{k: base.get(k) for k in FIGURED_METRICS + ["ece"]}},
        "improved": {"run": str(impr_dir), **{k: impr.get(k) for k in FIGURED_METRICS + ["ece"]}},
        "overall_delta": rows,
        "per_class_recall": per_class_rows,
        "baseline_alert": _alert_note(base_dir),
        "improved_alert": _alert_note(impr_dir),
    }
    (out_dir / "comparison.json").write_text(json.dumps(summary, indent=2))

    plot_model_comparison(
        [{"metric": r["metric"], "baseline": r["baseline"], "improved": r["improved"]} for r in rows],
        out_dir / "comparison.png",
        title=f"Baseline ({base_dir.name}) vs improved ({impr_dir.name}) — test set",
    )
    print(f"\n[done] wrote {out_dir/'comparison.json'} and {out_dir/'comparison.png'}")


def _alert_note(run_dir: Path) -> dict:
    mfile = run_dir / "metrics.json"
    if not mfile.exists():
        return {}
    m = json.loads(mfile.read_text())
    return {
        "argmax_melanoma_recall": m.get("melanoma_recall"),
        "alert": m.get("alert") or m.get("melanoma_threshold_analysis"),
    }


if __name__ == "__main__":
    main()
