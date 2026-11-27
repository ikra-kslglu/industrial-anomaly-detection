"""Image pre-processing implemented with NumPy + Pillow only.

Keeping this free of torch means the exact same code path is used by the
PyTorch backend, the ONNX backend and the lightweight serving image.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from anomalydet.config import IMAGENET_MEAN, IMAGENET_STD

_MEAN = np.asarray(IMAGENET_MEAN, dtype=np.float32).reshape(3, 1, 1)
_STD = np.asarray(IMAGENET_STD, dtype=np.float32).reshape(3, 1, 1)


def load_image(path: str | Path) -> Image.Image:
    with Image.open(path) as img:
        return img.convert("RGB")


def resize_center_crop(img: Image.Image, resize: int, crop: int, resample: int = Image.BILINEAR) -> Image.Image:
    """Resize the shorter side to ``resize`` and take a centred ``crop`` x ``crop`` patch."""
    w, h = img.size
    scale = resize / min(w, h)
    new_w, new_h = max(crop, round(w * scale)), max(crop, round(h * scale))
    img = img.resize((new_w, new_h), resample=resample)
    left = (new_w - crop) // 2
    top = (new_h - crop) // 2
    return img.crop((left, top, left + crop, top + crop))


def preprocess(img: Image.Image, resize: int = 256, crop: int = 224) -> np.ndarray:
    """PIL RGB image -> normalised float32 array of shape (3, crop, crop)."""
    img = resize_center_crop(img.convert("RGB"), resize, crop)
    arr = np.asarray(img, dtype=np.float32).transpose(2, 0, 1) / 255.0
    return (arr - _MEAN) / _STD


def preprocess_mask(mask: Image.Image, resize: int = 256, crop: int = 224) -> np.ndarray:
    """Ground-truth mask -> boolean array of shape (crop, crop)."""
    mask = resize_center_crop(mask.convert("L"), resize, crop, resample=Image.NEAREST)
    return np.asarray(mask) > 127


def to_display(arr: np.ndarray) -> np.ndarray:
    """Normalised (3, H, W) array -> uint8 (H, W, 3) image for visualisation."""
    img = arr * _STD + _MEAN
    return (np.clip(img, 0.0, 1.0).transpose(1, 2, 0) * 255).astype(np.uint8)
