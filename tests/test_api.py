"""API contract test with a fake embedder (skipped if FastAPI is not installed)."""

import io

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from anomalydet.config import PatchCoreConfig  # noqa: E402
from anomalydet.inference import Predictor  # noqa: E402
from anomalydet.patchcore import PatchCore  # noqa: E402
from tests.conftest import FakeEmbedder  # noqa: E402


@pytest.fixture
def client(tmp_path, monkeypatch):
    from app import api

    rng = np.random.default_rng(0)
    cfg = PatchCoreConfig(resize=64, crop=64, coreset_ratio=0.5, projection_dim=None, blur_sigma=1.0)
    model = PatchCore(cfg, FakeEmbedder()).fit(
        [rng.normal(0, 0.1, (3, 64, 64)).astype(np.float32) for _ in range(8)], verbose=False
    )
    model.calibrate([rng.normal(0, 0.1, (3, 64, 64)).astype(np.float32) for _ in range(4)])
    model.save(tmp_path / "widget")

    monkeypatch.setattr(api, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(api, "get_predictor", lambda c: Predictor(PatchCore.load(tmp_path / c, FakeEmbedder())))
    return TestClient(api.app)


def _png(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def test_root_redirects_to_docs(client):
    r = client.get("/", follow_redirects=False)
    assert r.status_code == 307 and r.headers["location"] == "/docs"


def test_health_lists_categories(client):
    assert client.get("/health").json()["categories"] == ["widget"]


def test_predict_flags_defect(client):
    img = np.full((64, 64, 3), 124, np.uint8)
    img[20:30, 20:30] = 255
    r = client.post("/predict?category=widget", files={"file": ("x.png", _png(img), "image/png")})
    assert r.status_code == 200
    body = r.json()
    assert body["is_anomaly"] is True and body["heatmap_png_base64"]


def test_predict_errors(client):
    r = client.post("/predict?category=nope", files={"file": ("x.png", b"123", "image/png")})
    assert r.status_code == 404
    r = client.post("/predict?category=widget", files={"file": ("x.png", b"not an image", "image/png")})
    assert r.status_code == 400
