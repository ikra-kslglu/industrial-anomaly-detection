"""Turning patch scores into full-resolution anomaly maps and coloured overlays."""

from __future__ import annotations

import numpy as np
from PIL import Image


def gaussian_kernel_1d(sigma: float) -> np.ndarray:
    radius = max(1, int(round(4.0 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel = np.exp(-0.5 * (x / sigma) ** 2)
    return kernel / kernel.sum()


def gaussian_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Separable Gaussian blur with reflect padding for a 2-D float array."""
    if sigma <= 0:
        return img.astype(np.float32, copy=True)
    kernel = gaussian_kernel_1d(sigma)
    pad = len(kernel) // 2
    out = np.pad(img.astype(np.float32), pad, mode="reflect")
    out = np.apply_along_axis(lambda r: np.convolve(r, kernel, mode="valid"), 1, out)
    out = np.apply_along_axis(lambda c: np.convolve(c, kernel, mode="valid"), 0, out)
    return out


def upsample(patch_scores: np.ndarray, size: int) -> np.ndarray:
    """Bilinear upsampling of an (h, w) score grid to (size, size)."""
    img = Image.fromarray(np.ascontiguousarray(patch_scores, dtype=np.float32))  # mode "F"
    return np.asarray(img.resize((size, size), resample=Image.BILINEAR), dtype=np.float32)


def anomaly_map(patch_scores: np.ndarray, size: int, sigma: float) -> np.ndarray:
    return gaussian_blur(upsample(patch_scores, size), sigma)


# Anchor points of the classic "jet" colormap, so serving needs no matplotlib.
_JET = np.array(
    [
        [0.0, 0.0, 0.5],
        [0.0, 0.0, 1.0],
        [0.0, 1.0, 1.0],
        [1.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.5, 0.0, 0.0],
    ],
    dtype=np.float32,
)
_JET_POS = np.array([0.0, 0.11, 0.36, 0.64, 0.89, 1.0], dtype=np.float32)


def colorize(values: np.ndarray) -> np.ndarray:
    """Map values in [0, 1] to uint8 RGB with the jet colormap."""
    v = np.clip(values, 0.0, 1.0)
    rgb = np.stack([np.interp(v, _JET_POS, _JET[:, c]) for c in range(3)], axis=-1)
    return (rgb * 255).astype(np.uint8)


def overlay(image: np.ndarray, amap: np.ndarray, vmin: float, vmax: float, alpha: float = 0.5) -> np.ndarray:
    """Blend a uint8 (H, W, 3) image with a colourised anomaly map."""
    norm = (amap - vmin) / max(vmax - vmin, 1e-8)
    heat = colorize(norm).astype(np.float32)
    blended = (1 - alpha) * image.astype(np.float32) + alpha * heat
    return blended.clip(0, 255).astype(np.uint8)
