"""MVTec AD dataset handling.

Expected layout (the official archive extracted into ``data/mvtec_ad``)::

    data/mvtec_ad/<category>/train/good/*.png
    data/mvtec_ad/<category>/test/<defect_type>/*.png
    data/mvtec_ad/<category>/ground_truth/<defect_type>/<name>_mask.png
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from anomalydet.config import PatchCoreConfig
from anomalydet.preprocessing import load_image, preprocess, preprocess_mask

MVTEC_CATEGORIES = (
    "bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather", "metal_nut",
    "pill", "screw", "tile", "toothbrush", "transistor", "wood", "zipper",
)  # fmt: skip

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp"}


@dataclass(frozen=True)
class Sample:
    path: Path
    label: int  # 0 = good, 1 = defective
    defect_type: str
    mask_path: Path | None = None


def list_samples(root: str | Path, category: str, split: str) -> list[Sample]:
    base = Path(root) / category / split
    if not base.is_dir():
        raise FileNotFoundError(f"{base} not found. Download MVTec AD and extract it into '{root}' (see README).")
    samples = []
    for defect_dir in sorted(p for p in base.iterdir() if p.is_dir()):
        defect = defect_dir.name
        for img_path in sorted(p for p in defect_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES):
            mask = None
            if defect != "good":
                candidate = Path(root) / category / "ground_truth" / defect / f"{img_path.stem}_mask.png"
                mask = candidate if candidate.exists() else None
            samples.append(Sample(img_path, int(defect != "good"), defect, mask))
    return samples


def load_images(samples: list[Sample], config: PatchCoreConfig) -> list[np.ndarray]:
    return [preprocess(load_image(s.path), config.resize, config.crop) for s in samples]


def load_masks(samples: list[Sample], config: PatchCoreConfig) -> np.ndarray:
    masks = np.zeros((len(samples), config.crop, config.crop), dtype=bool)
    for i, s in enumerate(samples):
        if s.mask_path is not None:
            with Image.open(s.mask_path) as m:
                masks[i] = preprocess_mask(m, config.resize, config.crop)
    return masks


def split_holdout(samples: list[Sample], fraction: float = 0.1, min_count: int = 5, seed: int = 0):
    """Split normal training samples into (fit, calibration) sets."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(samples))
    n_hold = min(max(min_count, int(round(len(samples) * fraction))), len(samples) // 2)
    hold = sorted(order[:n_hold].tolist())
    fit = sorted(order[n_hold:].tolist())
    return [samples[i] for i in fit], [samples[i] for i in hold]
