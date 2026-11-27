"""Shared fixtures: a synthetic 'factory' and a tiny NumPy embedder.

They let the whole PatchCore pipeline run in CI in a few seconds, without
torch, a GPU or the MVTec download.
"""

from __future__ import annotations

import numpy as np
import pytest

from anomalydet.config import PatchCoreConfig

SIZE = 64
CELL = 8


class FakeEmbedder:
    """(B, 3, H, W) -> (B, H/8, W/8, 6): per-cell channel means and stds."""

    name = "fake"

    def __call__(self, batch: np.ndarray) -> np.ndarray:
        b, c, h, w = batch.shape
        cells = batch.reshape(b, c, h // CELL, CELL, w // CELL, CELL)
        mean = cells.mean(axis=(3, 5))
        std = cells.std(axis=(3, 5))
        return np.concatenate([mean, std], axis=1).transpose(0, 2, 3, 1).astype(np.float32)


def make_image(rng: np.random.Generator, defect: tuple[int, int] | None = None) -> np.ndarray:
    """Smooth textured 'product surface', optionally with a bright square defect."""
    img = rng.normal(0.0, 0.1, size=(3, SIZE, SIZE)).astype(np.float32)
    if defect is not None:
        y, x = defect
        img[:, y : y + 8, x : x + 8] += 3.0
    return img


@pytest.fixture
def config() -> PatchCoreConfig:
    return PatchCoreConfig(resize=SIZE, crop=SIZE, coreset_ratio=0.25, projection_dim=None, blur_sigma=1.0)


@pytest.fixture
def embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def synthetic_data():
    rng = np.random.default_rng(42)
    train = [make_image(rng) for _ in range(20)]
    calib = [make_image(rng) for _ in range(15)]
    good = [make_image(rng) for _ in range(10)]
    defect_locs = [(8 * (i % 6) + 8, 8 * ((i * 3) % 6) + 8) for i in range(10)]
    bad = [make_image(rng, loc) for loc in defect_locs]
    return {"train": train, "calib": calib, "good": good, "bad": bad, "defect_locs": defect_locs}
