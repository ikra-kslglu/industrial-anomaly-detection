"""Feature-extraction backends: PyTorch (training/export) and ONNX Runtime (serving).

Both return locally-aware patch embeddings of shape (B, h, w, D):
mid-level ResNet features (layer2 + layer3), each smoothed with a 3x3 average
pool, the deeper map upsampled to the shallower map's resolution and the two
concatenated along channels (PatchCore, Section 3.1).
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from anomalydet.config import PatchCoreConfig

_LAYER_ORDER = ("layer1", "layer2", "layer3", "layer4")


def build_torch_module(config: PatchCoreConfig, pretrained: bool = True):
    """Create the torch.nn.Module that produces patch embeddings."""
    import torch
    import torch.nn.functional as F
    import torchvision
    from torch import nn

    unknown = set(config.layers) - set(_LAYER_ORDER)
    if unknown:
        raise ValueError(f"Unknown layers {unknown}; choose from {_LAYER_ORDER}")

    class PatchEmbedder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            net = getattr(torchvision.models, config.backbone)(weights="DEFAULT" if pretrained else None)
            self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
            last = max(_LAYER_ORDER.index(name) for name in config.layers)
            self.stages = nn.ModuleDict({name: getattr(net, name) for name in _LAYER_ORDER[: last + 1]})
            self.layers = tuple(config.layers)
            self.pool = nn.AvgPool2d(kernel_size=3, stride=1, padding=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = self.stem(x)
            feats = []
            for name, stage in self.stages.items():
                x = stage(x)
                if name in self.layers:
                    feats.append(self.pool(x))
            size = feats[0].shape[-2:]
            feats = [feats[0]] + [F.interpolate(f, size=size, mode="bilinear", align_corners=False) for f in feats[1:]]
            return torch.cat(feats, dim=1).permute(0, 2, 3, 1).contiguous()

    return PatchEmbedder().eval()


class TorchEmbedder:
    """NumPy-in / NumPy-out wrapper around the PyTorch module."""

    name = "torch-fp32"

    def __init__(self, config: PatchCoreConfig, device: str | None = None, pretrained: bool = True):
        import torch

        self._torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.module = build_torch_module(config, pretrained=pretrained).to(self.device)

    def __call__(self, batch: np.ndarray) -> np.ndarray:
        torch = self._torch
        with torch.inference_mode():
            x = torch.from_numpy(np.ascontiguousarray(batch, dtype=np.float32)).to(self.device)
            return self.module(x).float().cpu().numpy()


class OnnxEmbedder:
    """ONNX Runtime backend - no torch needed at inference time."""

    def __init__(self, path: str | Path, threads: int | None = None):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if threads:
            opts.intra_op_num_threads = threads
        providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
        self.session = ort.InferenceSession(str(path), sess_options=opts, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.path = Path(path)
        self.name = "onnx-int8" if "int8" in self.path.stem else "onnx-fp32"

    def __call__(self, batch: np.ndarray) -> np.ndarray:
        return self.session.run(None, {self.input_name: np.ascontiguousarray(batch, dtype=np.float32)})[0]

    @property
    def size_mb(self) -> float:
        return os.path.getsize(self.path) / 1e6


def onnx_paths(models_dir: str | Path, category: str) -> dict[str, Path]:
    """Conventional on-disk locations of the exported embedders."""
    models_dir = Path(models_dir)
    return {
        "onnx-fp32": models_dir / "onnx" / "embedder_fp32.onnx",
        "onnx-int8": models_dir / category / "embedder_int8.onnx",
    }


def make_embedder(backend: str, config: PatchCoreConfig, models_dir: str | Path = "models", category: str = ""):
    """Factory: backend is one of 'torch', 'onnx-fp32', 'onnx-int8'."""
    if backend == "torch":
        return TorchEmbedder(config)
    paths = onnx_paths(models_dir, category)
    if backend not in paths:
        raise ValueError(f"Unknown backend '{backend}'. Use torch, onnx-fp32 or onnx-int8.")
    if not paths[backend].exists():
        raise FileNotFoundError(f"{paths[backend]} not found. Run `anomalydet export --category {category}` first.")
    return OnnxEmbedder(paths[backend])
