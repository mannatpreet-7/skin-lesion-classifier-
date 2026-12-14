"""Dataset, lesion-level splitting and dataloaders for HAM10000."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms

# Canonical HAM10000 diagnostic classes (alphabetical -> stable integer labels).
CLASSES: list[str] = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
CLASS_FULLNAMES: dict[str, str] = {
    "akiec": "Actinic keratoses / intraepithelial carcinoma",
    "bcc": "Basal cell carcinoma",
    "bkl": "Benign keratosis-like lesions",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Melanocytic nevi (moles)",
    "vasc": "Vascular lesions",
}
MELANOMA = "mel"

# ImageNet statistics (the pretrained backbone expects these).
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def load_metadata(data_dir: str | Path) -> pd.DataFrame:
    """Load ``HAM10000_metadata.csv`` and validate the expected columns."""
    data_dir = Path(data_dir)
    csv = data_dir / "HAM10000_metadata.csv"
    if not csv.exists():
        raise FileNotFoundError(
            f"{csv} not found. Run `python -m src.download` first."
        )
    df = pd.read_csv(csv)
    required = {"lesion_id", "image_id", "dx"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"metadata is missing columns: {sorted(missing)}")
    unknown = set(df["dx"]) - set(CLASSES)
    if unknown:
        raise ValueError(f"unexpected diagnosis codes: {sorted(unknown)}")
    return df


def build_image_index(data_dir: str | Path) -> dict[str, Path]:
    """Map ``image_id`` -> file path across both image part folders."""
    data_dir = Path(data_dir)
    index: dict[str, Path] = {}
    for folder in sorted(data_dir.glob("HAM10000_images_part_*")):
        for p in folder.glob("*.jpg"):
            index[p.stem] = p
    if not index:
        raise FileNotFoundError(
            f"no images found under {data_dir}/HAM10000_images_part_*; "
            "run `python -m src.download` first."
        )
    return index


def assign_lesion_splits(
    df: pd.DataFrame,
    val_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = 42,
) -> pd.DataFrame:
    """Split by **lesion id**, stratifying on diagnosis.

    Every image of a given lesion ends up in exactly one split, so the model is
    never evaluated on a lesion it has already seen.  Stratifying on ``dx``
    keeps the class balance similar across train/val/test.
    """
    if val_size <= 0 or test_size <= 0 or val_size + test_size >= 1:
        raise ValueError("val_size and test_size must be positive and sum to < 1")

    # One row per lesion; a lesion has a single diagnosis in HAM10000.
    lesions = (
        df[["lesion_id", "dx"]]
        .drop_duplicates(subset="lesion_id")
        .reset_index(drop=True)
    )

    train_val, test = train_test_split(
        lesions, test_size=test_size, stratify=lesions["dx"], random_state=seed
    )
    rel_val = val_size / (1.0 - test_size)
    train, val = train_test_split(
        train_val, test_size=rel_val, stratify=train_val["dx"], random_state=seed
    )

    split_of = {}
    for name, part in (("train", train), ("val", val), ("test", test)):
        for lesion_id in part["lesion_id"]:
            split_of[lesion_id] = name

    out = df.copy()
    out["split"] = out["lesion_id"].map(split_of)
    out["label"] = out["dx"].map({c: i for i, c in enumerate(CLASSES)})
    return out


def assert_no_lesion_leakage(df: pd.DataFrame) -> None:
    """Fail loudly if any lesion appears in more than one split."""
    counts = df.groupby("lesion_id")["split"].nunique()
    leaks = counts[counts > 1]
    if len(leaks):
        raise AssertionError(
            f"lesion-level leakage detected for {len(leaks)} lesion(s), "
            f"e.g. {list(leaks.index[:5])}"
        )


@dataclass(frozen=True)
class SplitSummary:
    split: str
    n_images: int
    n_lesions: int


def summarize_splits(df: pd.DataFrame) -> list[SplitSummary]:
    return [
        SplitSummary(s, int(m.shape[0]), int(m["lesion_id"].nunique()))
        for s, m in df.groupby("split")
    ]


class HAM10000Dataset(Dataset):
    """PyTorch ``Dataset`` over a slice of the HAM10000 metadata."""

    def __init__(
        self,
        df: pd.DataFrame,
        image_index: dict[str, Path],
        transform: transforms.Compose | None = None,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.image_index = image_index
        self.transform = transform
        # Pre-resolve paths once so training does not hit the filesystem twice.
        self.paths = []
        self.labels = []
        self.image_ids = []
        for image_id, label in zip(self.df["image_id"], self.df["label"]):
            if image_id not in image_index:
                raise KeyError(f"image {image_id!r} not found on disk")
            self.paths.append(image_index[image_id])
            self.labels.append(int(label))
            self.image_ids.append(image_id)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        image = Image.open(self.paths[idx]).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, self.labels[idx]


def get_transforms(
    img_size: int = 224, train: bool = False, aug_strength: str = "basic"
) -> transforms.Compose:
    """ImageNet-style transforms for training / deterministic eval.

    ``aug_strength`` selects the training augmentation recipe: ``"basic"`` is the
    original pipeline, ``"strong"`` adds affine warps and heavier colour jitter
    to help the minority classes generalise.
    """
    if train:
        if aug_strength == "strong":
            return transforms.Compose(
                [
                    transforms.RandomResizedCrop(img_size, scale=(0.55, 1.0), ratio=(0.75, 1.33)),
                    transforms.RandomHorizontalFlip(),
                    transforms.RandomVerticalFlip(),
                    transforms.RandomAffine(
                        degrees=25, translate=(0.10, 0.10), scale=(0.90, 1.10), shear=10
                    ),
                    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
                    transforms.ToTensor(),
                    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
                ]
            )
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(img_size, scale=(0.7, 1.0), ratio=(0.8, 1.25)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.RandomRotation(20),
                transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.03),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )
    resize = int(round(img_size / 0.875))  # e.g. 256 for 224
    return transforms.Compose(
        [
            transforms.Resize(resize),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def compute_class_weights(labels: np.ndarray, num_classes: int = len(CLASSES)) -> torch.Tensor:
    """Inverse-frequency weights for ``CrossEntropyLoss`` (rare classes up-weighted)."""
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    counts[counts == 0] = 1.0
    weights = len(labels) / (num_classes * counts)
    return torch.tensor(weights, dtype=torch.float32)


def build_dataloaders(
    df: pd.DataFrame,
    image_index: dict[str, Path],
    img_size: int = 224,
    batch_size: int = 32,
    num_workers: int = 4,
    balanced: bool = True,
    seed: int = 42,
    aug_strength: str = "basic",
):
    """Create train/val/test dataloaders.

    ``balanced=True`` uses a :class:`WeightedRandomSampler` so the rare classes
    (e.g. dermatofibroma) are seen as often as the common ``nv`` class.
    Returns ``(loaders, train_labels)``.
    """
    train_df = df[df["split"] == "train"]
    val_df = df[df["split"] == "val"]
    test_df = df[df["split"] == "test"]

    train_ds = HAM10000Dataset(
        train_df, image_index, get_transforms(img_size, train=True, aug_strength=aug_strength)
    )
    val_ds = HAM10000Dataset(val_df, image_index, get_transforms(img_size, train=False))
    test_ds = HAM10000Dataset(test_df, image_index, get_transforms(img_size, train=False))

    sampler = None
    if balanced:
        labels = np.asarray(train_ds.labels)
        counts = np.bincount(labels, minlength=len(CLASSES)).astype(np.float64)
        counts[counts == 0] = 1.0
        sample_weights = (1.0 / counts)[labels]
        sampler = WeightedRandomSampler(
            weights=torch.as_tensor(sample_weights, dtype=torch.double),
            num_samples=len(labels),
            replacement=True,
            generator=torch.Generator().manual_seed(seed),
        )

    # Persistent workers avoid re-spawning processes every epoch (a large
    # overhead on Windows); prefetch keeps the GPU fed.
    common = dict(
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )
    if num_workers > 0:
        common["prefetch_factor"] = 4
    g = torch.Generator().manual_seed(seed)
    loaders = {
        "train": DataLoader(
            train_ds, batch_size=batch_size, sampler=sampler, shuffle=sampler is None,
            drop_last=False, generator=g, **common,
        ),
        "val": DataLoader(val_ds, batch_size=batch_size, shuffle=False, **common),
        "test": DataLoader(test_ds, batch_size=batch_size, shuffle=False, **common),
    }
    return loaders, np.asarray(train_ds.labels)
