"""Export the patch embedder to ONNX and quantise it to INT8 for CPU / edge inference."""

from __future__ import annotations

import shutil
import tempfile
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from anomalydet.backends import build_torch_module
from anomalydet.config import PatchCoreConfig


def export_onnx(config: PatchCoreConfig, out_path: str | Path, opset: int = 17) -> Path:
    """Export the PyTorch patch embedder with a dynamic batch dimension."""
    import torch

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    module = build_torch_module(config).cpu().eval()
    dummy = torch.randn(1, 3, config.crop, config.crop)
    kwargs = dict(
        input_names=["images"],
        output_names=["embeddings"],
        dynamic_axes={"images": {0: "batch"}, "embeddings": {0: "batch"}},
        opset_version=opset,
    )
    try:  # the classic TorchScript exporter handles this simple CNN most reliably
        torch.onnx.export(module, (dummy,), str(out_path), dynamo=False, **kwargs)
    except TypeError:  # older torch without the `dynamo` argument
        torch.onnx.export(module, (dummy,), str(out_path), **kwargs)

    # Sanity check: ONNX Runtime must reproduce the PyTorch output.
    import onnxruntime as ort

    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    with torch.inference_mode():
        expected = module(dummy).numpy()
    got = sess.run(None, {"images": dummy.numpy()})[0]
    max_err = float(np.abs(expected - got).max())
    if max_err > 1e-3:
        raise RuntimeError(f"ONNX output differs from PyTorch (max abs err {max_err:.2e}).")
    print(f"  exported {out_path} ({out_path.stat().st_size / 1e6:.1f} MB, max abs err {max_err:.1e})")
    return out_path


def quantize_int8(fp32_path: str | Path, out_path: str | Path, calibration_images: Sequence[np.ndarray]) -> Path:
    """Static INT8 quantisation (QDQ, per-channel weights) calibrated on normal images.

    Static quantisation is used instead of dynamic because almost all compute in
    a CNN is in Conv layers, which dynamic quantisation leaves in float.
    """
    from onnxruntime.quantization import (
        CalibrationDataReader,
        QuantFormat,
        QuantType,
        quantize_static,
    )

    class _Reader(CalibrationDataReader):
        def __init__(self) -> None:
            self._it = iter(calibration_images)

        def get_next(self):
            img = next(self._it, None)
            return None if img is None else {"images": img[None].astype(np.float32)}

    fp32_path, out_path = Path(fp32_path), Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "prep.onnx"
        try:  # shape inference + graph cleanup improves quantisation coverage
            from onnxruntime.quantization.shape_inference import quant_pre_process

            quant_pre_process(str(fp32_path), str(src))
        except Exception as exc:  # noqa: BLE001 - optional step, fall back to the raw model
            print(f"  (pre-processing skipped: {exc})")
            shutil.copy(fp32_path, src)
        quantize_static(
            str(src),
            str(out_path),
            _Reader(),
            quant_format=QuantFormat.QDQ,
            per_channel=True,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
        )
    print(f"  quantised {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")
    return out_path
