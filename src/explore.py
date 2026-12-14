"""Exploratory data analysis: class balance, sample grid, split overview.

    python -m src.explore --data-dir data/raw --out-dir outputs
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from .data import (  # noqa: E402
    CLASSES,
    CLASS_FULLNAMES,
    assign_lesion_splits,
    build_image_index,
    load_metadata,
    summarize_splits,
)
from .plots import plot_sample_images  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default="data/raw")
    ap.add_argument("--out-dir", default="outputs")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    df = load_metadata(args.data_dir)
    index = build_image_index(args.data_dir)
    df = assign_lesion_splits(df)

    print(f"images={len(df)}  lesions={df.lesion_id.nunique()}  classes={df.dx.nunique()}")
    print("\nimages per class:")
    print(df.dx.value_counts().to_string())
    print("\nlesions per class:")
    print(df.groupby("dx").lesion_id.nunique().to_string())
    print("\nsplit overview (images/lesions):")
    for s in summarize_splits(df):
        print(f"  {s.split:5s} {s.n_images:5d}/{s.n_lesions:5d}")

    # Class distribution plot.
    counts = df.dx.value_counts().reindex(CLASSES)
    fig, ax = plt.subplots(figsize=(9, 5))
    colors = ["#d62728" if c == "mel" else "#4c72b0" for c in CLASSES]
    bars = ax.bar(CLASSES, counts.values, color=colors)
    ax.set_ylabel("images")
    ax.set_title("HAM10000 class distribution — melanoma highlighted")
    for b, v in zip(bars, counts.values):
        ax.text(b.get_x() + b.get_width() / 2, v, str(int(v)), ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(out / "class_distribution.png", dpi=150)
    plt.close(fig)

    # Sample grid.
    df["path"] = df["image_id"].map(index)
    plot_sample_images(df, out / "sample_images.png", per_class=5)
    print(f"\n[explore] figures written to {out.resolve()}")


if __name__ == "__main__":
    main()
