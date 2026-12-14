"""Training configuration."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path


@dataclass
class Config:
    # Data
    data_dir: str = "data/raw"
    out_dir: str = "outputs"
    img_size: int = 224
    val_size: float = 0.15
    test_size: float = 0.15

    # Model
    arch: str = "resnet18"
    pretrained: bool = True

    # Optimisation
    batch_size: int = 32
    epochs: int = 20
    freeze_epochs: int = 1  # train head only for the first N epochs, then unfreeze
    lr_backbone: float = 1e-4
    lr_head: float = 1e-3
    weight_decay: float = 1e-4
    label_smoothing: float = 0.05
    grad_clip: float = 1.0
    patience: int = 6
    resume: bool = False  # continue from <out_dir>/last.pt if present

    # Class imbalance
    balanced: bool = True  # WeightedRandomSampler
    use_class_weights: bool = True  # inverse-frequency weights in the loss
    loss: str = "focal"  # ce | weighted_ce | focal
    focal_gamma: float = 2.0
    aug_strength: str = "strong"  # basic | strong

    # Misc
    num_workers: int = 4
    seed: int = 42
    amp: bool = True
    tta: bool = True  # flip/rotate test-time augmentation for evaluation
    calibration: bool = True  # fit temperature scaling on the validation set
    melanoma_recall_target: float = 0.90

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        data = json.loads(Path(path).read_text())
        valid = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in valid})
