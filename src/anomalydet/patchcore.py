"""PatchCore: memory-bank based anomaly detection (Roth et al., CVPR 2022).

The model itself is pure NumPy. Feature extraction is delegated to an
``Embedder`` - any callable mapping a batch of pre-processed images
(B, 3, H, W) to patch embeddings (B, h, w, D). That makes it possible to swap a
PyTorch backbone for an ONNX / INT8 one without touching the algorithm, and to
unit-test the algorithm with a tiny fake embedder.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from anomalydet.config import PatchCoreConfig
from anomalydet.knn import nearest_distances
from anomalydet.maps import anomaly_map
from anomalydet.sampling import greedy_coreset

Embedder = Callable[[np.ndarray], np.ndarray]

MODEL_FILE = "model.npz"
META_FILE = "model.json"


THRESHOLD_METHODS = ("meanstd", "robust", "max")


def threshold_from_scores(scores: np.ndarray, method: str = "meanstd", k_std: float = 3.0) -> float:
    scores = np.asarray(scores, dtype=np.float64)
    if method == "meanstd":
        return float(scores.mean() + k_std * scores.std())
    if method == "robust":
        median = np.median(scores)
        mad = 1.4826 * np.median(np.abs(scores - median))
        return float(median + k_std * mad)
    if method == "max":
        return float(scores.max())
    raise ValueError(f"Unknown threshold method '{method}'. Choose from {THRESHOLD_METHODS}.")


def _batches(items: Sequence[np.ndarray], batch_size: int):
    for start in range(0, len(items), batch_size):
        yield np.stack(items[start : start + batch_size]).astype(np.float32)


class PatchCore:
    def __init__(self, config: PatchCoreConfig | None = None, embedder: Embedder | None = None):
        self.config = config or PatchCoreConfig()
        self.embedder = embedder
        self.memory_bank: np.ndarray | None = None
        self.feature_shape: tuple[int, int] | None = None
        self.threshold: float | None = None
        self.map_low: float = 0.0
        self.stats: dict = {}

    # ------------------------------------------------------------------ fit
    def fit(self, images: Sequence[np.ndarray], batch_size: int = 8, verbose: bool = True) -> PatchCore:
        """Build the memory bank from defect-free, pre-processed images."""
        self._require_embedder()
        t0 = time.perf_counter()
        chunks = []
        for i, batch in enumerate(_batches(images, batch_size)):
            emb = self.embedder(batch)
            self.feature_shape = (int(emb.shape[1]), int(emb.shape[2]))
            # float16 halves RAM for the full patch matrix; precision loss is negligible here.
            chunks.append(emb.reshape(-1, emb.shape[-1]).astype(np.float16))
            if verbose:
                done = min((i + 1) * batch_size, len(images))
                print(f"\r  embedding train images {done}/{len(images)}", end="", flush=True)
        if verbose:
            print()
        features = np.concatenate(chunks)
        t_embed = time.perf_counter() - t0

        idx = greedy_coreset(
            features,
            ratio=self.config.coreset_ratio,
            projection_dim=self.config.projection_dim,
            seed=self.config.seed,
        )
        self.memory_bank = features[idx].astype(np.float32)
        self.stats = {
            "n_train_images": len(images),
            "n_patches": int(features.shape[0]),
            "memory_bank_size": int(self.memory_bank.shape[0]),
            "embedding_dim": int(self.memory_bank.shape[1]),
            "embed_seconds": round(t_embed, 2),
            "coreset_seconds": round(time.perf_counter() - t0 - t_embed, 2),
        }
        if verbose:
            print(
                f"  memory bank: {self.stats['memory_bank_size']} / {self.stats['n_patches']} patches"
                f" (coreset {self.stats['coreset_seconds']}s)"
            )
        return self

    def calibrate(
        self,
        normal_images: Sequence[np.ndarray],
        method: str = "meanstd",
        k_std: float = 3.0,
        batch_size: int = 8,
    ) -> float:
        """Set the decision threshold from held-out *normal* images only.

        No defective sample is needed, which mirrors how such a system is set up
        in a real factory before any defect has been collected. The raw scores
        are stored so the threshold can be re-derived later without re-embedding
        (see ``set_threshold``).
        """
        scores, maps = self.predict(normal_images, batch_size=batch_size)
        self.map_low = float(np.percentile(maps, 1))
        self.stats["calibration_scores"] = [round(float(s), 4) for s in scores]
        return self.set_threshold(method, k_std)

    def set_threshold(self, method: str = "meanstd", k_std: float = 3.0) -> float:
        """Derive the threshold from the stored calibration scores.

        - ``meanstd``: mean + k * std. The default.
        - ``robust``:  median + k * 1.4826 * MAD. Ignores outliers in the
          calibration set but becomes very tight when normal scores are similar.
        - ``max``:     the highest calibration score. Zero false alarms on the
          calibration set, but one unusual "good" image can push it far up.
          On MVTec bottle this cost 2 missed defects (see README).
        """
        scores = np.asarray(self.stats.get("calibration_scores", []), dtype=np.float64)
        if scores.size == 0:
            raise RuntimeError("No calibration scores stored; run calibrate() first (re-run `anomalydet fit`).")
        self.threshold = threshold_from_scores(scores, method, k_std)
        self.stats.update(
            {
                "calibration_images": int(scores.size),
                "calibration_score_mean": float(scores.mean()),
                "calibration_score_std": float(scores.std()),
                "threshold_method": method,
                "threshold_k_std": k_std,
            }
        )
        return self.threshold

    # -------------------------------------------------------------- predict
    def patch_scores(self, batch: np.ndarray) -> np.ndarray:
        """(B, 3, H, W) -> (B, h, w) nearest-neighbour distance of each patch."""
        self._require_embedder()
        if self.memory_bank is None:
            raise RuntimeError("Model is not fitted.")
        emb = self.embedder(batch.astype(np.float32))
        b, h, w, d = emb.shape
        dists, _ = nearest_distances(emb.reshape(-1, d), self.memory_bank)
        return dists.reshape(b, h, w)

    def predict(self, images: Sequence[np.ndarray], batch_size: int = 8) -> tuple[np.ndarray, np.ndarray]:
        """Return image-level scores (N,) and pixel anomaly maps (N, crop, crop)."""
        scores, maps = [], []
        for batch in _batches(images, batch_size):
            ps = self.patch_scores(batch)
            scores.append(ps.reshape(len(ps), -1).max(axis=1))
            maps.extend(anomaly_map(p, self.config.crop, self.config.blur_sigma) for p in ps)
        return np.concatenate(scores), np.stack(maps)

    # ------------------------------------------------------------ persist
    def save(self, directory: str | Path) -> Path:
        if self.memory_bank is None:
            raise RuntimeError("Nothing to save: model is not fitted.")
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(directory / MODEL_FILE, memory_bank=self.memory_bank.astype(np.float32))
        meta = {
            "config": self.config.to_dict(),
            "feature_shape": list(self.feature_shape) if self.feature_shape else None,
            "threshold": self.threshold,
            "map_low": self.map_low,
            "stats": self.stats,
        }
        (directory / META_FILE).write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return directory

    @classmethod
    def load(cls, directory: str | Path, embedder: Embedder | None = None) -> PatchCore:
        directory = Path(directory)
        meta = json.loads((directory / META_FILE).read_text(encoding="utf-8"))
        model = cls(PatchCoreConfig.from_dict(meta["config"]), embedder=embedder)
        with np.load(directory / MODEL_FILE) as data:
            model.memory_bank = data["memory_bank"]
        model.feature_shape = tuple(meta["feature_shape"]) if meta.get("feature_shape") else None
        model.threshold = meta.get("threshold")
        model.map_low = meta.get("map_low", 0.0)
        model.stats = meta.get("stats", {})
        return model

    def _require_embedder(self) -> None:
        if self.embedder is None:
            raise RuntimeError("No embedder attached. Pass one to PatchCore(...) or PatchCore.load(...).")
