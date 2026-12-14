"""Evaluate a trained checkpoint on a held-out split.

    python -m src.evaluate --checkpoint outputs/runs/resnet18/best.pt --split test

Uses the calibration temperature and validation-derived alert threshold stored in
the checkpoint, applies flip/rotation TTA, and writes metrics + figures.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .calibration import apply_temperature
from .config import Config
from .data import (
    CLASSES,
    assert_no_lesion_leakage,
    assign_lesion_splits,
    build_dataloaders,
    build_image_index,
    load_metadata,
)
from .engine import evaluate_logits, evaluate_tta, pick_device, seed_everything
from .metrics import alert_metrics, compute_metrics
from .models import build_model
from .plots import (
    plot_confusion_matrix,
    plot_per_class_recall,
    plot_reliability_diagram,
    plot_roc_curves,
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", default="outputs/runs/resnet18/best.pt")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--out-dir", default=None, help="defaults to the checkpoint's folder")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--num-workers", type=int, default=0)
    args = ap.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = Config(**ckpt.get("config", {}))
    temperature = float(ckpt.get("temperature", 1.0))
    threshold = ckpt.get("alert_threshold")
    out_dir = Path(args.out_dir or Path(args.checkpoint).parent)
    out_dir.mkdir(parents=True, exist_ok=True)

    seed_everything(cfg.seed)
    device = pick_device()

    df = load_metadata(cfg.data_dir)
    image_index = build_image_index(cfg.data_dir)
    df = assign_lesion_splits(df, cfg.val_size, cfg.test_size, cfg.seed)
    assert_no_lesion_leakage(df)

    loaders, _ = build_dataloaders(
        df, image_index, img_size=cfg.img_size, batch_size=args.batch_size,
        num_workers=args.num_workers, balanced=False, seed=cfg.seed,
    )

    model = build_model(ckpt["arch"], num_classes=len(CLASSES), pretrained=False).to(device)
    model.load_state_dict(ckpt["model_state"])

    y_true, logits = (evaluate_tta if cfg.tta else evaluate_logits)(model, loaders[args.split], device)
    raw_probs = torch.softmax(logits, dim=1).numpy()
    cal_probs = apply_temperature(logits, temperature)

    metrics = compute_metrics(y_true, cal_probs)
    metrics["split"] = args.split
    metrics["checkpoint_epoch"] = ckpt.get("epoch")
    metrics["temperature"] = temperature
    metrics["ece_raw"] = compute_metrics(y_true, raw_probs)["ece"]
    metrics["tta"] = cfg.tta
    if threshold is not None:
        metrics["alert"] = alert_metrics(y_true, cal_probs, float(threshold))

    (out_dir / f"metrics_{args.split}.json").write_text(json.dumps(metrics, indent=2))
    plot_confusion_matrix(np.array(metrics["confusion_matrix"]), CLASSES,
                          out_dir / f"confusion_matrix_{args.split}.png",
                          title="Confusion matrix (calibrated)")
    plot_confusion_matrix(np.array(metrics["confusion_matrix"]), CLASSES,
                          out_dir / f"confusion_matrix_normalized_{args.split}.png",
                          normalize=True, title="Confusion matrix (row-normalised)")
    plot_per_class_recall(metrics["per_class"], out_dir / f"per_class_recall_{args.split}.png")
    plot_roc_curves(y_true, cal_probs, CLASSES, out_dir / f"roc_curves_{args.split}.png")
    plot_reliability_diagram(metrics["reliability_bins"], metrics["ece"],
                             out_dir / f"reliability_{args.split}.png")

    print(f"[{args.split}] acc={metrics['accuracy']:.4f} bal_acc={metrics['balanced_accuracy']:.4f} "
          f"macro_f1={metrics['macro_f1']:.4f} auc={metrics['macro_roc_auc_ovr']:.4f}")
    print(f"[{args.split}] melanoma recall={metrics['melanoma_recall']:.4f} "
          f"precision={metrics['melanoma_precision']:.4f}  ECE={metrics['ece']:.4f}")
    if "alert" in metrics:
        a = metrics["alert"]
        print(f"[{args.split}] alert p>={a['threshold']:.3f}: recall={a['melanoma_recall']:.4f} "
              f"precision={a['melanoma_precision']:.4f} specificity={a['melanoma_specificity']:.4f}")


if __name__ == "__main__":
    main()
