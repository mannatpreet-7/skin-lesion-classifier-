"""Prediction utilities (+ CLI) for the HAM10000 classifier.

The low-level ``load_model`` / ``predict`` helpers are unchanged; on top of them
this module adds a richer :func:`analyze` used by the web app:

* temperature-calibrated probabilities,
* top-3 predictions with full lesion names,
* melanoma alert using a validation-derived threshold,
* input-quality warnings,
* uncertainty flag,
* Grad-CAM overlay.

CLI::

    python -m src.predict --image path/to/lesion.jpg
    python -m src.predict --image a.jpg b.jpg --checkpoint outputs/runs/resnet18/best.pt
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .calibration import apply_temperature, uncertainty_flag
from .config import Config
from .data import CLASSES, CLASS_FULLNAMES, MELANOMA, get_transforms
from .engine import pick_device
from .gradcam import GradCAM, get_target_layer, overlay_heatmap
from .models import build_model
from .quality import check_image_quality

MEL_IDX = CLASSES.index(MELANOMA)


def load_model(checkpoint: str | Path, device: torch.device):
    """Load a checkpoint -> ``(model, transform, cfg)`` (unchanged behaviour)."""
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    cfg = Config(**ckpt.get("config", {}))
    model = build_model(ckpt["arch"], num_classes=len(CLASSES), pretrained=False).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    transform = get_transforms(cfg.img_size, train=False)
    return model, transform, cfg


def load_checkpoint_meta(checkpoint: str | Path) -> dict:
    """Read calibration temperature / alert threshold saved by training."""
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    return {
        "arch": ckpt.get("arch", "resnet18"),
        "temperature": float(ckpt.get("temperature", 1.0)),
        "alert_threshold": ckpt.get("alert_threshold"),
        "epoch": ckpt.get("epoch"),
        "test_metrics": ckpt.get("test_metrics"),
        "config": Config(**ckpt.get("config", {})),
    }


@torch.no_grad()
def predict(model, transform, images: list[Image.Image], device: torch.device) -> torch.Tensor:
    """Calibrated-agnostic softmax probabilities (unchanged behaviour)."""
    batch = torch.stack([transform(im.convert("RGB")) for im in images]).to(device)
    return torch.softmax(model(batch).float(), dim=1).cpu()


def _logits(model, transform, image: Image.Image, device: torch.device) -> torch.Tensor:
    model.eval()
    x = transform(image.convert("RGB")).unsqueeze(0).to(device)
    return model(x).float()[0].detach().cpu()


def gradcam_overlay(
    model, transform, image: Image.Image, device: torch.device, arch: str, class_idx: int
) -> Image.Image | None:
    """Compute a Grad-CAM overlay for *class_idx* (single image)."""
    try:
        model.eval()
        x = transform(image.convert("RGB")).unsqueeze(0).to(device)
        gradcam = GradCAM(model, get_target_layer(model, arch))
        cam, _ = gradcam(x, class_idx=class_idx)
        gradcam.close()
        model.zero_grad(set_to_none=True)
        return overlay_heatmap(image, cam)
    except Exception as exc:  # never let explainability break a prediction
        print(f"[gradcam] skipped: {exc}")
        return None


def analyze(
    model,
    transform,
    image: Image.Image,
    device: torch.device,
    temperature: float = 1.0,
    threshold: float | None = None,
    arch: str = "resnet18",
    with_gradcam: bool = True,
) -> dict:
    """Full analysis of a single image for the UI/CLI."""
    logits = _logits(model, transform, image, device)
    raw_probs = torch.softmax(logits, dim=0).numpy()
    cal_probs = apply_temperature(logits.unsqueeze(0), temperature)[0]

    order = np.argsort(cal_probs)[::-1]
    top3 = [
        {"code": CLASSES[i], "name": CLASS_FULLNAMES[CLASSES[i]], "probability": float(cal_probs[i])}
        for i in order[:3]
    ]

    mel_prob = float(cal_probs[MEL_IDX])
    thr = 0.5 if threshold is None else float(threshold)
    alert = {
        "triggered": mel_prob >= thr,
        "melanoma_probability": mel_prob,
        "threshold": thr,
    }

    result = {
        "probs": {c: float(cal_probs[i]) for i, c in enumerate(CLASSES)},
        "raw_probs": {c: float(raw_probs[i]) for i, c in enumerate(CLASSES)},
        "top3": top3,
        "predicted": CLASSES[order[0]],
        "alert": alert,
        "uncertainty": uncertainty_flag(cal_probs),
        "quality": check_image_quality(image),
        "temperature": float(temperature),
        "gradcam": None,
    }
    if with_gradcam:
        result["gradcam"] = gradcam_overlay(model, transform, image, device, arch, int(order[0]))
    return result


def _print_result(path: Path, result: dict) -> None:
    print(f"\n{path.name}")
    print("  top-3 predictions:")
    for rank, item in enumerate(result["top3"], 1):
        print(f"    {rank}. {item['code']:>6s}  {item['name']:<45s} {item['probability']*100:5.1f}%")
    alert = result["alert"]
    if alert["triggered"]:
        print(f"  !! MELANOMA ALERT: p(mel)={alert['melanoma_probability']*100:.1f}% "
              f">= threshold {alert['threshold']*100:.0f}%")
    else:
        print(f"  melanoma probability {alert['melanoma_probability']*100:.1f}% "
              f"< threshold {alert['threshold']*100:.0f}%")
    if result["uncertainty"]["uncertain"]:
        print(f"  [uncertain] {result['uncertainty']['reason']}")
    if result["quality"]["warnings"]:
        print("  [input quality] " + "; ".join(result["quality"]["warnings"]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", default="outputs/runs/resnet18/best.pt")
    ap.add_argument("--image", nargs="+", required=True)
    ap.add_argument("--mel-threshold", type=float, default=None,
                    help="override the checkpoint's validation-derived threshold")
    ap.add_argument("--no-gradcam", action="store_true")
    ap.add_argument("--save-gradcam", default=None, help="directory to save Grad-CAM PNGs")
    args = ap.parse_args()

    device = pick_device()
    model, transform, _ = load_model(args.checkpoint, device)
    meta = load_checkpoint_meta(args.checkpoint)
    threshold = args.mel_threshold if args.mel_threshold is not None else meta["alert_threshold"]
    temperature = meta["temperature"]

    for raw_path in args.image:
        path = Path(raw_path)
        image = Image.open(path).convert("RGB")
        result = analyze(model, transform, image, device, temperature=temperature,
                         threshold=threshold, arch=meta["arch"], with_gradcam=not args.no_gradcam)
        _print_result(path, result)
        if args.save_gradcam and result["gradcam"] is not None:
            out = Path(args.save_gradcam); out.mkdir(parents=True, exist_ok=True)
            result["gradcam"].save(out / f"{path.stem}_gradcam.png")
            print(f"  gradcam -> {out / (path.stem + '_gradcam.png')}")


if __name__ == "__main__":
    main()
