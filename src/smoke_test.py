"""End-to-end smoke test on a tiny synthetic HAM10000-shaped dataset.

Verifies the whole pipeline (splitting, dataloaders, transfer learning, metrics,
plots) without needing the real 3 GB download.  Great for CI or a quick check.

    python -m src.smoke_test
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from .config import Config
from .data import CLASSES


def make_synthetic_dataset(root: str | Path, lesions_per_class: int = 10, seed: int = 0) -> Path:
    """Write a miniature metadata CSV plus two image folders."""
    rng = np.random.default_rng(seed)
    root = Path(root)
    (root / "HAM10000_images_part_1").mkdir(parents=True, exist_ok=True)
    (root / "HAM10000_images_part_2").mkdir(parents=True, exist_ok=True)

    rows = []
    counter = 0
    for cls in CLASSES:
        for lesion in range(lesions_per_class):
            lesion_id = f"SYN_{cls}_{lesion:03d}"
            n_images = int(rng.integers(2, 5))
            for k in range(n_images):
                image_id = f"ISIC_{counter:07d}"
                counter += 1
                # Colour-coded per class so a model can actually learn something.
                base = np.array([(i + 1) * 30 for i in range(3)], dtype=np.uint8)
                base[CLASSES.index(cls) % 3] = 200
                noise = rng.integers(0, 60, size=(64, 64, 3), dtype=np.uint8)
                arr = np.clip(base + noise, 0, 255).astype(np.uint8)
                part = "HAM10000_images_part_1" if counter % 2 else "HAM10000_images_part_2"
                Image.fromarray(arr).save(root / part / f"{image_id}.jpg")
                rows.append(
                    {"lesion_id": lesion_id, "image_id": image_id, "dx": cls,
                     "dx_type": "histo", "age": 50.0, "sex": "male", "localization": "back"}
                )
    df = pd.DataFrame(rows)
    df.to_csv(root / "HAM10000_metadata.csv", index=False)
    print(f"[synthetic] wrote {len(df)} images / {df.lesion_id.nunique()} lesions to {root}")
    return root


def main() -> None:
    from .train import main as train_main

    with tempfile.TemporaryDirectory() as tmp:
        data_dir = make_synthetic_dataset(Path(tmp) / "raw")
        cfg = Config(
            data_dir=str(data_dir),
            out_dir=str(Path(tmp) / "out"),
            arch="resnet18",
            img_size=64,
            batch_size=16,
            epochs=2,
            freeze_epochs=1,
            num_workers=0,
            val_size=0.2,
            test_size=0.2,
            patience=10,
            seed=0,
            # The synthetic data is high-contrast and can overflow fp16 BatchNorm
            # statistics; run the smoke test in fp32 with plain CE for stability.
            amp=False,
            loss="ce",
            use_class_weights=False,
            aug_strength="basic",
        )
        metrics = train_main(cfg)
        assert 0.0 <= metrics["accuracy"] <= 1.0
        assert "melanoma_recall" in metrics
        assert Path(cfg.out_dir, "confusion_matrix.png").exists()
        print("\n[smoke] pipeline OK - all artifacts produced.")


if __name__ == "__main__":
    main()
