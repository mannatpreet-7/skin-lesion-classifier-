"""Lightweight input-quality checks for uploaded images.

These are **heuristics**, not a gate: they warn when an image looks blurry,
too dark/bright, low-resolution or unlikely to be a dermatoscopic photograph
(e.g. a document screenshot).  Thresholds are deliberately conservative so a
usable image is never blocked.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter
from scipy import ndimage

# Empirically calibrated on 60 HAM10000 images: sharp JPEGs have Laplacian
# variance ~4e-4 (5th pct) to ~2e-3 (95th pct); Gaussian-blur radius>=1 drops to
# ~1.1e-4 or below. 2e-4 therefore flags genuinely soft images but not sharp ones.
BLUR_VARIANCE_THRESHOLD = 2.0e-4
MIN_SIDE = 200
MIN_BRIGHTNESS = 0.20
MAX_BRIGHTNESS = 0.95
MIN_SATURATION = 0.05
MAX_WHITE_FRACTION = 0.30
MAX_ASPECT_RATIO = 2.2


def _blur_variance(gray: np.ndarray) -> float:
    """Variance of the Laplacian — low values indicate a blurry/soft image."""
    return float(ndimage.laplace(gray).var())


def check_image_quality(pil_image: Image.Image) -> dict:
    """Return ``{status, warnings, metrics}`` for an uploaded image."""
    img = pil_image.convert("RGB")
    rgb = np.asarray(img).astype(np.float32)
    gray = np.asarray(img.convert("L")).astype(np.float32) / 255.0
    saturation = float(np.asarray(img.convert("HSV"))[:, :, 1].mean() / 255.0)
    height, width = gray.shape
    aspect = max(height, width) / max(min(height, width), 1)
    white_fraction = float((rgb.min(axis=2) > 245).mean())
    blur = _blur_variance(gray)
    brightness = float(gray.mean())

    warnings: list[str] = []
    if min(height, width) < MIN_SIDE:
        warnings.append(
            f"Low resolution ({width}x{height}) — details below {MIN_SIDE}px are unreliable."
        )
    if blur < BLUR_VARIANCE_THRESHOLD:
        warnings.append("Image looks blurry or out of focus; sharpness may limit reliability.")
    if brightness < MIN_BRIGHTNESS:
        warnings.append("Image is very dark; lesion detail may be hidden.")
    elif brightness > MAX_BRIGHTNESS:
        warnings.append("Image looks over-exposed/washed out.")
    if saturation < MIN_SATURATION:
        warnings.append("Very low colour saturation — the image may be grayscale.")
    if white_fraction > MAX_WHITE_FRACTION:
        warnings.append(
            "Large plain-white area detected — this may not be a dermatoscopic photo."
        )
    if aspect > MAX_ASPECT_RATIO:
        warnings.append("Unusual aspect ratio; the image may be a crop or screenshot.")

    return {
        "status": "caution" if warnings else "ok",
        "warnings": warnings,
        "metrics": {
            "width": int(width),
            "height": int(height),
            "brightness": round(brightness, 3),
            "saturation": round(saturation, 3),
            "blur_variance": round(blur, 5),
            "white_fraction": round(white_fraction, 3),
        },
    }
