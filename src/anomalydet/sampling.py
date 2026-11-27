"""Greedy k-center coreset subsampling (PatchCore, Section 3.2)."""

from __future__ import annotations

import numpy as np


def random_projection(features: np.ndarray, dim: int | None, seed: int = 0, chunk_size: int = 65536) -> np.ndarray:
    """Johnson-Lindenstrauss projection to ``dim`` dimensions (float32).

    Works chunk by chunk so a large float16 feature matrix never has to be
    materialised in float32 at full width.
    """
    n, d = features.shape
    if dim is None or dim >= d:
        return features.astype(np.float32, copy=False)
    rng = np.random.default_rng(seed)
    proj = rng.standard_normal((d, dim)).astype(np.float32) / np.sqrt(dim)
    out = np.empty((n, dim), dtype=np.float32)
    for start in range(0, n, chunk_size):
        stop = start + chunk_size
        out[start:stop] = features[start:stop].astype(np.float32) @ proj
    return out


def greedy_coreset(
    features: np.ndarray,
    ratio: float,
    projection_dim: int | None = 128,
    seed: int = 0,
) -> np.ndarray:
    """Select indices of a coreset that approximately covers ``features``.

    Iteratively picks the point farthest from everything selected so far
    (minimax facility location). Distances are computed on a random projection
    to keep each iteration cheap.

    Returns:
        Sorted int64 array of selected row indices.
    """
    n = features.shape[0]
    if n == 0:
        raise ValueError("Cannot build a coreset from an empty feature matrix.")
    if not 0 < ratio <= 1:
        raise ValueError(f"ratio must be in (0, 1], got {ratio}")
    k = max(1, int(round(n * ratio)))
    if k >= n:
        return np.arange(n, dtype=np.int64)

    x = random_projection(features, projection_dim, seed=seed)
    sq_norms = np.einsum("ij,ij->i", x, x)
    rng = np.random.default_rng(seed)

    selected = np.empty(k, dtype=np.int64)
    min_dist = np.full(n, np.inf, dtype=np.float32)
    idx = int(rng.integers(n))
    count = 0
    for i in range(k):
        selected[i] = idx
        count = i + 1
        dist = sq_norms - 2.0 * (x @ x[idx]) + sq_norms[idx]
        np.minimum(min_dist, np.maximum(dist, 0.0), out=min_dist)
        idx = int(np.argmax(min_dist))
        if min_dist[idx] <= 0.0:  # every remaining point duplicates a selected one
            break
    return np.sort(selected[:count])
