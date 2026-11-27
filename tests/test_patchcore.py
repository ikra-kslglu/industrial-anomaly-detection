"""End-to-end PatchCore behaviour on the synthetic factory from conftest.py."""

import numpy as np
import pytest

from anomalydet.metrics import image_auroc, pixel_auroc
from anomalydet.patchcore import PatchCore


@pytest.fixture
def fitted(config, embedder, synthetic_data):
    model = PatchCore(config, embedder).fit(synthetic_data["train"], batch_size=4, verbose=False)
    model.calibrate(synthetic_data["calib"])
    return model


def test_fit_builds_compressed_memory_bank(fitted, synthetic_data):
    n_patches = len(synthetic_data["train"]) * 8 * 8
    assert fitted.feature_shape == (8, 8)
    assert fitted.memory_bank.shape == (round(n_patches * 0.25), 6)
    assert fitted.stats["n_patches"] == n_patches
    assert fitted.threshold is not None


def test_detects_and_localises_defects(fitted, synthetic_data):
    images = synthetic_data["good"] + synthetic_data["bad"]
    labels = np.array([0] * 10 + [1] * 10)
    scores, maps = fitted.predict(images, batch_size=3)
    assert scores.shape == (20,) and maps.shape == (20, 64, 64)
    assert image_auroc(labels, scores) == 1.0

    # Every defect is flagged; at most one good part is rejected at the calibrated threshold.
    assert np.all(scores[10:] >= fitted.threshold)
    assert np.sum(scores[:10] >= fitted.threshold) <= 1

    masks = np.zeros((20, 64, 64), dtype=bool)
    for i, (y, x) in enumerate(synthetic_data["defect_locs"]):
        masks[10 + i, y : y + 8, x : x + 8] = True
        peak = np.unravel_index(maps[10 + i].argmax(), (64, 64))
        assert y - 4 <= peak[0] < y + 12 and x - 4 <= peak[1] < x + 12
    assert pixel_auroc(masks, maps) > 0.95


def test_save_load_roundtrip(fitted, embedder, synthetic_data, tmp_path):
    fitted.save(tmp_path / "m")
    loaded = PatchCore.load(tmp_path / "m", embedder=embedder)
    np.testing.assert_array_equal(loaded.memory_bank, fitted.memory_bank)
    assert loaded.threshold == pytest.approx(fitted.threshold)
    assert loaded.config == fitted.config
    a, _ = fitted.predict(synthetic_data["bad"][:2])
    b, _ = loaded.predict(synthetic_data["bad"][:2])
    np.testing.assert_allclose(a, b)


def test_errors_without_embedder_or_fit(config, embedder):
    with pytest.raises(RuntimeError):
        PatchCore(config).fit([np.zeros((3, 64, 64), np.float32)])
    with pytest.raises(RuntimeError):
        PatchCore(config, embedder).predict([np.zeros((3, 64, 64), np.float32)])
    with pytest.raises(RuntimeError):
        PatchCore(config, embedder).save("unused")


def test_threshold_methods_and_outlier_sensitivity():
    from anomalydet.patchcore import threshold_from_scores

    # 20 typical normal scores plus one unusual "good" image, as observed on MVTec bottle.
    scores = np.r_[np.linspace(12.0, 13.0, 20), 17.2]
    assert threshold_from_scores(scores, "max") == pytest.approx(17.2)
    assert threshold_from_scores(scores, "robust") < threshold_from_scores(scores, "meanstd") < 17.2
    with pytest.raises(ValueError):
        threshold_from_scores(scores, "nope")


def test_set_threshold_without_reembedding(fitted):
    original = fitted.threshold
    fitted.embedder = None  # proves no feature extraction is needed
    assert fitted.set_threshold("max") >= fitted.set_threshold("robust", k_std=0.0)
    assert fitted.set_threshold("meanstd") == pytest.approx(original)
    assert fitted.stats["threshold_method"] == "meanstd"
