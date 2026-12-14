"""Download the HAM10000 dataset (real JPEGs + metadata).

The canonical Kaggle release (``kmader/skin-cancer-mnist-ham10000``) needs a
Kaggle account/API token.  HAM10000 is also mirrored on Hugging Face, and this
module fetches the raw images and the metadata CSV from there so the project can
be reproduced without credentials.

Resulting layout (identical to the Kaggle release)::

    data/raw/
        HAM10000_metadata.csv
        HAM10000_images_part_1/ISIC_*.jpg   (5000 files)
        HAM10000_images_part_2/ISIC_*.jpg   (5015 files)

Usage::

    python -m src.download                 # -> ./data/raw
    python -m src.download --dest data/raw
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ID = "ShiroOnigami23/skin-cancer-ham10000-dataset"
ALLOW_PATTERNS = [
    "HAM10000_metadata.csv",
    "HAM10000_consolidated.csv",
    "dataset_info.json",
    "splits/*",
    "HAM10000_images_part_1/*",
    "HAM10000_images_part_2/*",
]
N_IMAGES = 10015


def download(dest: str | Path = "data/raw") -> Path:
    """Download HAM10000 into *dest* and sanity-check the result."""
    from huggingface_hub import snapshot_download

    dest = Path(dest).expanduser().resolve()
    dest.mkdir(parents=True, exist_ok=True)
    print(f"[download] fetching {REPO_ID} -> {dest}")
    snapshot_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        local_dir=str(dest),
        allow_patterns=ALLOW_PATTERNS,
    )

    images = list(dest.glob("HAM10000_images_part_*/*.jpg"))
    if len(images) != N_IMAGES:
        print(
            f"[download] WARNING: found {len(images)} images, expected {N_IMAGES}",
            file=sys.stderr,
        )
    else:
        print(f"[download] OK: {len(images)} images, metadata at {dest / 'HAM10000_metadata.csv'}")
    return dest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dest", default="data/raw", help="destination directory")
    args = ap.parse_args()
    download(args.dest)


if __name__ == "__main__":
    main()
