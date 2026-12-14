"""Train the HAM10000 classifier with transfer learning.

Improvements over the baseline pipeline:

* class-imbalance aware loss (weighted CE or focal loss) + strong augmentation;
* the melanoma alert threshold is selected on the **validation** set (no test leakage);
* temperature-scaling probability calibration fitted on validation logits;
* flip/rotation test-time augmentation;
* per-run output directory with resumable checkpoints.

Example::

    python -m src.train --arch resnet18 --loss focal --epochs 18 --out-dir outputs/runs/resnet18
    python -m src.train --arch efficientnet_b0 --out-dir outputs/runs/efficientnet_b0
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from .calibration import apply_temperature, fit_temperature
from .config import Config
from .data import (
    CLASSES,
    assert_no_lesion_leakage,
    assign_lesion_splits,
    build_dataloaders,
    build_image_index,
    compute_class_weights,
    load_metadata,
    summarize_splits,
)
from .engine import (
    evaluate_logits,
    evaluate_tta,
    make_grad_scaler,
    pick_device,
    seed_everything,
    train_one_epoch,
)
from .losses import build_loss
from .metrics import alert_metrics, compute_metrics, tune_melanoma_threshold
from .models import build_model, build_optimizer, count_parameters, unfreeze_all
from .plots import (
    plot_confusion_matrix,
    plot_per_class_recall,
    plot_reliability_diagram,
    plot_roc_curves,
    plot_training_curves,
)


def parse_args() -> Config:
    ap = argparse.ArgumentParser(description=__doc__)
    defaults = Config()
    for field_name, value in asdict(defaults).items():
        flag = "--" + field_name.replace("_", "-")
        if isinstance(value, bool):
            ap.add_argument(flag, dest=field_name, action=argparse.BooleanOptionalAction, default=value)
        else:
            ap.add_argument(flag, dest=field_name, type=type(value), default=value)
    return Config(**vars(ap.parse_args()))


def _split_logits(model, loader, device, tta: bool):
    """Validation/test logits, optionally with flip/rotation TTA."""
    return evaluate_tta(model, loader, device) if tta else evaluate_logits(model, loader, device)


def main(cfg: Config) -> dict:
    seed_everything(cfg.seed)
    device = pick_device()
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg.save(out_dir / "config.json")

    print(f"[setup] device={device} arch={cfg.arch} img={cfg.img_size} batch={cfg.batch_size} "
          f"loss={cfg.loss} aug={cfg.aug_strength} tta={cfg.tta} calib={cfg.calibration}")

    # --- data -------------------------------------------------------------
    df = load_metadata(cfg.data_dir)
    image_index = build_image_index(cfg.data_dir)
    df = assign_lesion_splits(df, val_size=cfg.val_size, test_size=cfg.test_size, seed=cfg.seed)
    assert_no_lesion_leakage(df)
    df.to_csv(out_dir / "splits.csv", index=False)

    print("[data] lesion-level split (images / lesions):")
    for s in summarize_splits(df):
        print(f"    {s.split:5s}  {s.n_images:5d} / {s.n_lesions:5d}")

    loaders, train_labels = build_dataloaders(
        df, image_index, img_size=cfg.img_size, batch_size=cfg.batch_size,
        num_workers=cfg.num_workers, balanced=cfg.balanced, seed=cfg.seed,
        aug_strength=cfg.aug_strength,
    )

    class_weights = None
    if cfg.use_class_weights or cfg.loss == "weighted_ce":
        class_weights = compute_class_weights(train_labels)
        class_weights = class_weights / class_weights.mean()  # keep loss scale stable
        class_weights = class_weights.to(device)
        print("[loss] class weights:", np.round(class_weights.cpu().numpy(), 3).tolist())
    criterion = build_loss(cfg.loss, class_weights, cfg.label_smoothing, cfg.focal_gamma)
    print(f"[loss] {type(criterion).__name__}")

    # --- model ------------------------------------------------------------
    model = build_model(
        cfg.arch, num_classes=len(CLASSES), pretrained=cfg.pretrained,
        freeze_backbone=cfg.freeze_epochs > 0,
    ).to(device)
    total, trainable = count_parameters(model)
    print(f"[model] {cfg.arch}: {total/1e6:.1f}M params ({trainable/1e6:.1f}M trainable)")

    optimizer = build_optimizer(model, cfg.lr_backbone, cfg.lr_head, cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    scaler = make_grad_scaler(device) if cfg.amp else None

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [],
               "val_macro_f1": [], "val_melanoma_recall": []}
    best = {"score": -1.0, "epoch": -1}
    start_epoch = 1
    last_path = out_dir / "last.pt"

    if cfg.resume and last_path.exists():
        ck = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model_state"])
        if not ck.get("frozen", False):
            unfreeze_all(model)
        optimizer = build_optimizer(model, cfg.lr_backbone, cfg.lr_head, cfg.weight_decay)
        optimizer.load_state_dict(ck["optimizer_state"])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
        scheduler.load_state_dict(ck["scheduler_state"])
        if scaler is not None and ck.get("scaler_state"):
            scaler.load_state_dict(ck["scaler_state"])
        history, best, start_epoch = ck["history"], ck["best"], ck["epoch"] + 1
        print(f"[resume] continuing from epoch {start_epoch}")

    for epoch in range(start_epoch, cfg.epochs + 1):
        t0 = time.time()

        if cfg.freeze_epochs > 0 and epoch == cfg.freeze_epochs + 1:
            print(f"[epoch {epoch}] unfreezing backbone for full fine-tuning")
            unfreeze_all(model)
            optimizer = build_optimizer(model, cfg.lr_backbone, cfg.lr_head, cfg.weight_decay)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(1, cfg.epochs - cfg.freeze_epochs)
            )

        tr = train_one_epoch(model, loaders["train"], criterion, optimizer, device, scaler,
                             grad_clip=cfg.grad_clip)
        scheduler.step()

        bad = [k for k, v in model.state_dict().items() if not torch.isfinite(v).all()]
        if bad:
            raise RuntimeError(f"non-finite tensors after epoch {epoch}: {bad[:6]}")

        y_val, val_logits = evaluate_logits(model, loaders["val"], device)
        val_probs = torch.softmax(val_logits, dim=1).numpy()
        val_metrics = compute_metrics(y_val, val_probs)
        # Reuse the forward pass we already did to monitor the validation loss.
        val_loss = float(criterion(
            val_logits.to(device), torch.as_tensor(y_val, device=device)
        ).item())

        history["train_loss"].append(tr["loss"])
        history["val_loss"].append(val_loss)
        history["train_acc"].append(tr["accuracy"])
        history["val_acc"].append(val_metrics["accuracy"])
        history["val_macro_f1"].append(val_metrics["macro_f1"])
        history["val_melanoma_recall"].append(val_metrics["melanoma_recall"])

        print(
            f"[epoch {epoch:02d}/{cfg.epochs}] train_loss={tr['loss']:.4f} train_acc={tr['accuracy']:.4f} | "
            f"val_acc={val_metrics['accuracy']:.4f} macroF1={val_metrics['macro_f1']:.4f} "
            f"bal_acc={val_metrics['balanced_accuracy']:.4f} mel_recall={val_metrics['melanoma_recall']:.4f} "
            f"({time.time()-t0:.0f}s)"
        )

        if val_metrics["macro_f1"] > best["score"]:
            best.update(score=val_metrics["macro_f1"], epoch=epoch)
            torch.save(
                {
                    "model_state": model.state_dict(), "arch": cfg.arch,
                    "num_classes": len(CLASSES), "classes": CLASSES,
                    "config": asdict(cfg), "epoch": epoch, "val_metrics": val_metrics,
                },
                out_dir / "best.pt",
            )

        frozen = cfg.freeze_epochs > 0 and epoch <= cfg.freeze_epochs
        torch.save(
            {
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "scaler_state": scaler.state_dict() if scaler is not None else None,
                "history": history, "best": best, "epoch": epoch, "frozen": frozen,
            },
            last_path,
        )

    (out_dir / "history.json").write_text(json.dumps(history, indent=2))
    plot_training_curves(history, out_dir / "training_curves.png")

    # --- calibration + threshold on the VALIDATION set --------------------
    print(f"[post] loading best checkpoint (epoch {best['epoch']})")
    ckpt = torch.load(out_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])

    y_val, val_logits = _split_logits(model, loaders["val"], device, cfg.tta)
    temperature = fit_temperature(val_logits, y_val) if cfg.calibration else 1.0
    val_probs_cal = apply_temperature(val_logits, temperature)
    val_metrics_cal = compute_metrics(y_val, val_probs_cal)
    print(f"[calib] temperature={temperature:.3f}  val ECE={val_metrics_cal['ece']:.4f} "
          f"(balanced_acc={val_metrics_cal['balanced_accuracy']:.4f})")

    thr = tune_melanoma_threshold(y_val, val_probs_cal, cfg.melanoma_recall_target)
    print(f"[threshold] selected on VALIDATION: p(mel)>={thr['threshold']:.3f} -> "
          f"recall={thr['recall']:.3f} precision={thr['precision']:.3f} specificity={thr['specificity']:.3f}")

    # --- final test evaluation -------------------------------------------
    y_test, test_logits = _split_logits(model, loaders["test"], device, cfg.tta)
    test_probs_raw = torch.softmax(test_logits, dim=1).numpy()
    test_probs_cal = apply_temperature(test_logits, temperature)
    metrics_raw = compute_metrics(y_test, test_probs_raw)
    metrics_cal = compute_metrics(y_test, test_probs_cal)
    test_alert = alert_metrics(y_test, test_probs_cal, thr["threshold"])

    metrics = dict(metrics_cal)  # headline metrics are the calibrated ones
    metrics.update({
        "arch": cfg.arch,
        "best_epoch": best["epoch"],
        "selection_metric": "val_macro_f1",
        "tta": cfg.tta,
        "temperature": temperature,
        "calibration": {
            "temperature": temperature,
            "ece_raw": metrics_raw["ece"],
            "ece_calibrated": metrics_cal["ece"],
        },
        "raw": metrics_raw,
        "val": val_metrics_cal,
        "alert": {
            "target_recall": cfg.melanoma_recall_target,
            "threshold": thr["threshold"],
            "selected_on": "validation",
            "validation": thr,
            "test": test_alert,
        },
        # backwards-compatible key; now derived from validation, applied to test
        "melanoma_threshold_analysis": {
            "target_recall": cfg.melanoma_recall_target,
            "threshold": thr["threshold"],
            "recall": test_alert["melanoma_recall"],
            "precision": test_alert["melanoma_precision"],
            "specificity": test_alert["melanoma_specificity"],
        },
    })

    np.save(out_dir / "test_probs.npy", test_probs_cal)
    np.save(out_dir / "test_probs_raw.npy", test_probs_raw)
    np.save(out_dir / "test_labels.npy", y_test)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # persist calibration + threshold inside the checkpoint for the app
    ckpt["temperature"] = temperature
    ckpt["alert_threshold"] = thr["threshold"]
    ckpt["calibration"] = metrics["calibration"]
    ckpt["test_metrics"] = metrics_cal
    torch.save(ckpt, out_dir / "best.pt")

    plot_confusion_matrix(np.array(metrics["confusion_matrix"]), CLASSES,
                          out_dir / "confusion_matrix.png", normalize=False,
                          title="Test confusion matrix (calibrated, counts)")
    plot_confusion_matrix(np.array(metrics["confusion_matrix"]), CLASSES,
                          out_dir / "confusion_matrix_normalized.png", normalize=True,
                          title="Test confusion matrix (calibrated, row-normalised)")
    plot_per_class_recall(metrics["per_class"], out_dir / "per_class_recall.png")
    plot_roc_curves(y_test, test_probs_cal, CLASSES, out_dir / "roc_curves.png")
    plot_reliability_diagram(metrics["reliability_bins"], metrics["ece"],
                             out_dir / "reliability_diagram.png")

    print("\n" + "=" * 66)
    print(f"TEST (calibrated, TTA={cfg.tta})  acc={metrics['accuracy']:.4f} "
          f"bal_acc={metrics['balanced_accuracy']:.4f}")
    print(f"      macro_f1={metrics['macro_f1']:.4f}  macro_auc={metrics['macro_roc_auc_ovr']:.4f} "
          f"top3={metrics['top3_accuracy']:.4f}")
    print(f"      argmax melanoma recall={metrics['melanoma_recall']:.4f} "
          f"precision={metrics['melanoma_precision']:.4f}")
    print(f"      ECE raw={metrics_raw['ece']:.4f} -> calibrated={metrics_cal['ece']:.4f}")
    print(f"      ALERT p(mel)>={thr['threshold']:.3f} (val): recall={test_alert['melanoma_recall']:.4f} "
          f"precision={test_alert['melanoma_precision']:.4f} specificity={test_alert['melanoma_specificity']:.4f}")
    print("=" * 66)
    print(f"[done] artifacts in {out_dir.resolve()}")
    return metrics


if __name__ == "__main__":
    main(parse_args())
