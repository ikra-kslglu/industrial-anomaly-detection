"""Exact nearest-neighbour search against the memory bank (NumPy, batched)."""

from __future__ import annotations

import numpy as np


def nearest_distances(queries: np.ndarray, bank: np.ndarray, batch_size: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    """Euclidean distance from every query to its nearest bank vector.

    Uses ||q - m||^2 = ||q||^2 - 2 q.m + ||m||^2 so each batch is one matrix
    multiplication. For memory banks of a few thousand to tens of thousands of
    vectors this is as fast as an approximate index and has no extra dependency.

    Returns:
        (distances, indices), both of shape (n_queries,).
    """
    queries = queries.astype(np.float32, copy=False)
    bank = bank.astype(np.float32, copy=False)
    bank_sq = np.einsum("ij,ij->i", bank, bank)
    n = queries.shape[0]
    dists = np.empty(n, dtype=np.float32)
    idxs = np.empty(n, dtype=np.int64)
    for start in range(0, n, batch_size):
        q = queries[start : start + batch_size]
        d2 = np.einsum("ij,ij->i", q, q)[:, None] - 2.0 * (q @ bank.T) + bank_sq[None, :]
        best = np.argmin(d2, axis=1)
        idxs[start : start + len(q)] = best
        dists[start : start + len(q)] = np.sqrt(np.maximum(d2[np.arange(len(q)), best], 0.0))
    return dists, idxs
