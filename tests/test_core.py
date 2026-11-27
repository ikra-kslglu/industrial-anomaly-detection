import numpy as np
import pytest
from PIL import Image

from anomalydet.knn import nearest_distances
from anomalydet.maps import anomaly_map, colorize, gaussian_blur, overlay
from anomalydet.metrics import best_f1, classification_report, image_auroc, pixel_auroc
from anomalydet.preprocessing import preprocess, preprocess_mask, to_display
from anomalydet.sampling import greedy_coreset, random_projection


# ------------------------------------------------------------------ coreset
def test_coreset_size_and_uniqueness():
    x = np.random.default_rng(0).normal(size=(1000, 16)).astype(np.float32)
    idx = greedy_coreset(x, ratio=0.05, projection_dim=None)
    assert len(idx) == 50
    assert len(np.unique(idx)) == 50
    assert np.all(np.diff(idx) > 0)


def test_coreset_covers_every_cluster():
    rng = np.random.default_rng(0)
    centers = np.array([[0, 0], [100, 0], [0, 100], [100, 100]], dtype=np.float32)
    x = np.concatenate([c + rng.normal(size=(250, 2)) for c in centers]).astype(np.float32)
    idx = greedy_coreset(x, ratio=4 / 1000, projection_dim=None)
    assert sorted(set(i // 250 for i in idx)) == [0, 1, 2, 3]


def test_coreset_stops_on_duplicates_and_handles_full_ratio():
    x = np.zeros((10, 4), dtype=np.float32)
    assert len(greedy_coreset(x, ratio=0.5, projection_dim=None)) == 1
    assert len(greedy_coreset(np.eye(5, dtype=np.float32), ratio=1.0)) == 5


def test_coreset_rejects_bad_ratio():
    with pytest.raises(ValueError):
        greedy_coreset(np.ones((4, 2), dtype=np.float32), ratio=0)


def test_random_projection_shape_and_float16_input():
    x = np.random.default_rng(0).normal(size=(300, 64)).astype(np.float16)
    p = random_projection(x, 8, chunk_size=100)
    assert p.shape == (300, 8) and p.dtype == np.float32


# ---------------------------------------------------------------------- knn
def test_nearest_distances_matches_brute_force():
    rng = np.random.default_rng(1)
    q = rng.normal(size=(257, 12)).astype(np.float32)
    bank = rng.normal(size=(40, 12)).astype(np.float32)
    d, i = nearest_distances(q, bank, batch_size=50)
    full = np.linalg.norm(q[:, None, :] - bank[None, :, :], axis=-1)
    np.testing.assert_array_equal(i, full.argmin(1))
    np.testing.assert_allclose(d, full.min(1), rtol=1e-4, atol=1e-4)


# --------------------------------------------------------------------- maps
def test_gaussian_blur_preserves_mass_and_shape():
    img = np.zeros((32, 32), dtype=np.float32)
    img[16, 16] = 1.0
    out = gaussian_blur(img, 2.0)
    assert out.shape == img.shape
    assert out.sum() == pytest.approx(1.0, abs=1e-3)
    assert np.unravel_index(out.argmax(), out.shape) == (16, 16)


def test_anomaly_map_upsamples_and_keeps_peak_location():
    patch = np.zeros((8, 8), dtype=np.float32)
    patch[2, 5] = 1.0
    amap = anomaly_map(patch, 64, sigma=2.0)
    assert amap.shape == (64, 64)
    y, x = np.unravel_index(amap.argmax(), amap.shape)
    assert 12 <= y <= 27 and 36 <= x <= 51


def test_colorize_and_overlay():
    rgb = colorize(np.array([0.0, 1.0]))
    assert rgb.shape == (2, 3) and rgb.dtype == np.uint8
    assert rgb[0, 2] > rgb[0, 0] and rgb[1, 0] > rgb[1, 2]  # blue -> red
    out = overlay(np.zeros((4, 4, 3), np.uint8), np.ones((4, 4)), vmin=0, vmax=1)
    assert out.shape == (4, 4, 3)


# ------------------------------------------------------------ preprocessing
def test_preprocess_shapes_and_roundtrip():
    img = Image.fromarray(np.full((300, 400, 3), 128, dtype=np.uint8))
    arr = preprocess(img, resize=256, crop=224)
    assert arr.shape == (3, 224, 224) and arr.dtype == np.float32
    back = to_display(arr)
    assert back.shape == (224, 224, 3)
    assert abs(int(back[0, 0, 0]) - 128) <= 1


def test_preprocess_mask_is_boolean_and_nearest():
    m = np.zeros((256, 256), dtype=np.uint8)
    m[100:150, 100:150] = 255
    out = preprocess_mask(Image.fromarray(m), resize=256, crop=224)
    assert out.dtype == bool and out.shape == (224, 224)
    assert set(np.unique(out)) == {False, True}


# ------------------------------------------------------------------ metrics
def test_metrics_on_perfect_and_random_scores():
    labels = np.array([0, 0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    assert image_auroc(labels, scores) == 1.0
    f1, thr = best_f1(labels, scores)
    assert f1 == 1.0 and 0.3 < thr <= 0.8
    rep = classification_report(labels, scores, 0.5)
    assert rep["tp"] == 2 and rep["fp"] == 0 and rep["accuracy"] == 1.0

    masks = np.zeros((2, 4, 4), dtype=bool)
    masks[1, :2, :2] = True
    maps = masks.astype(np.float32)
    assert pixel_auroc(masks, maps) == 1.0
    assert np.isnan(pixel_auroc(np.zeros((1, 2, 2), bool), np.zeros((1, 2, 2))))
