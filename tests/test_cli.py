"""CLI smoke test on a tiny fake MVTec-style folder (no torch, no download)."""

import json

import numpy as np
import pytest
from PIL import Image

from anomalydet import backends, cli
from tests.conftest import FakeEmbedder


def _texture(rng, defect=False):
    img = (128 + rng.normal(0, 10, size=(256, 256, 3))).clip(0, 255).astype(np.uint8)
    mask = np.zeros((256, 256), dtype=np.uint8)
    if defect:
        y, x = rng.integers(40, 180, size=2)
        img[y : y + 30, x : x + 30] = 255
        mask[y : y + 30, x : x + 30] = 255
    return img, mask


@pytest.fixture
def fake_mvtec(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    root = tmp_path / "mvtec"
    for split, defect, n in [("train", "good", 12), ("test", "good", 5), ("test", "scratch", 5)]:
        d = root / "widget" / split / defect
        d.mkdir(parents=True)
        for i in range(n):
            img, mask = _texture(rng, defect != "good")
            Image.fromarray(img).save(d / f"{i:03d}.png")
            if defect != "good":
                gt = root / "widget" / "ground_truth" / defect
                gt.mkdir(parents=True, exist_ok=True)
                Image.fromarray(mask).save(gt / f"{i:03d}_mask.png")
    monkeypatch.setattr(backends, "make_embedder", lambda *a, **k: FakeEmbedder())
    return root


def test_fit_evaluate_report_predict(fake_mvtec, tmp_path, capsys):
    common = ["--category", "widget", "--data", str(fake_mvtec),
              "--models", str(tmp_path / "models"), "--results", str(tmp_path / "results")]  # fmt: skip
    cli.main(["fit", *common, "--coreset-ratio", "0.1"])
    assert (tmp_path / "models" / "widget" / "model.npz").exists()

    cli.main(["calibrate", *common, "--threshold-method", "max"])
    assert "threshold options" in capsys.readouterr().out
    cli.main(["calibrate", *common, "--threshold-method", "meanstd"])

    cli.main(["evaluate", *common])
    metrics = json.loads((tmp_path / "results" / "widget" / "metrics.json").read_text())
    assert metrics["image_auroc"] == 1.0
    assert metrics["pixel_auroc"] > 0.9
    assert metrics["at_calibrated_threshold"]["recall"] == 1.0
    assert "scratch" in metrics["per_defect"]
    assert (tmp_path / "results" / "widget" / "examples_hardest_defects.png").exists()

    cli.main(["report", *common])
    assert "widget" in (tmp_path / "results" / "summary.md").read_text()

    img = fake_mvtec / "widget" / "test" / "scratch" / "000.png"
    cli.main(["predict", *common, "--backend", "torch", "--save-overlay", str(img)])
    out = capsys.readouterr().out
    assert '"is_anomaly": true' in out
    assert (img.parent / "000_heatmap.png").exists()


def test_benchmark_with_and_without_refit(fake_mvtec, tmp_path):
    common = ["--category", "widget", "--data", str(fake_mvtec),
              "--models", str(tmp_path / "models"), "--results", str(tmp_path / "results")]  # fmt: skip
    cli.main(["fit", *common, "--coreset-ratio", "0.1"])
    cli.main(["benchmark", *common, "--backends", "torch", "--runs", "2"])
    cli.main(["benchmark", *common, "--backends", "torch", "--runs", "2", "--refit-bank"])
    plain = json.loads((tmp_path / "results" / "widget" / "benchmark.json").read_text())
    refit = json.loads((tmp_path / "results" / "widget" / "benchmark_refit.json").read_text())
    assert plain[0]["image_auroc"] == refit[0]["image_auroc"] == 1.0
    assert "re-fitted" in (tmp_path / "results" / "widget" / "benchmark_refit.md").read_text()
