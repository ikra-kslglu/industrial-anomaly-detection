"""High-level single-image inference used by the CLI, the Gradio demo and the API."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from anomalydet.maps import overlay
from anomalydet.patchcore import PatchCore
from anomalydet.preprocessing import preprocess, to_display


@dataclass
class Prediction:
    score: float
    threshold: float
    is_anomaly: bool
    anomaly_map: np.ndarray  # (crop, crop) float32
    overlay: np.ndarray  # (crop, crop, 3) uint8
    latency_ms: float

    def to_dict(self) -> dict:
        return {
            "score": round(self.score, 4),
            "threshold": round(self.threshold, 4),
            "is_anomaly": self.is_anomaly,
            "latency_ms": round(self.latency_ms, 1),
        }


class Predictor:
    def __init__(self, model: PatchCore):
        if model.threshold is None:
            raise ValueError("Model has no threshold; run calibration (anomalydet fit does it).")
        self.model = model

    @classmethod
    def from_dir(cls, models_dir: str | Path, category: str, backend: str = "auto") -> Predictor:
        from anomalydet.backends import make_embedder, onnx_paths

        models_dir = Path(models_dir)
        model = PatchCore.load(models_dir / category)
        if backend == "auto":
            backend = "onnx-fp32" if onnx_paths(models_dir, category)["onnx-fp32"].exists() else "torch"
        model.embedder = make_embedder(backend, model.config, models_dir, category)
        return cls(model)

    def predict(self, image: Image.Image) -> Prediction:
        cfg = self.model.config
        x = preprocess(image, cfg.resize, cfg.crop)
        t0 = time.perf_counter()
        scores, maps = self.model.predict([x], batch_size=1)
        latency = (time.perf_counter() - t0) * 1000
        score, amap = float(scores[0]), maps[0]
        thr = float(self.model.threshold)
        vis = overlay(to_display(x), amap, vmin=self.model.map_low, vmax=thr * 1.25)
        return Prediction(score, thr, score >= thr, amap, vis, latency)
