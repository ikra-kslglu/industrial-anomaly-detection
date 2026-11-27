"""Evaluation on the MVTec AD test split, plus qualitative failure analysis figures."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from anomalydet.data import list_samples, load_images, load_masks
from anomalydet.maps import overlay
from anomalydet.metrics import best_f1, classification_report, image_auroc, pixel_auroc
from anomalydet.patchcore import PatchCore
from anomalydet.preprocessing import to_display


def evaluate(model: PatchCore, data_root: str | Path, category: str, batch_size: int = 8) -> dict:
    samples = list_samples(data_root, category, "test")
    images = load_images(samples, model.config)
    masks = load_masks(samples, model.config)
    labels = np.array([s.label for s in samples])

    t0 = time.perf_counter()
    scores, maps = model.predict(images, batch_size=batch_size)
    seconds = time.perf_counter() - t0

    f1_max, f1_thr = best_f1(labels, scores)
    per_defect = {}
    for defect in sorted({s.defect_type for s in samples} - {"good"}):
        sel = np.array([s.defect_type in (defect, "good") for s in samples])
        per_defect[defect] = {
            "n": int(sum(s.defect_type == defect for s in samples)),
            "image_auroc": image_auroc(labels[sel], scores[sel]),
            "detected_at_threshold": float(
                np.mean(scores[np.array([s.defect_type == defect for s in samples])] >= model.threshold)
            ),
        }
    result = {
        "category": category,
        "backend": getattr(model.embedder, "name", "unknown"),
        "n_test": len(samples),
        "n_defective": int(labels.sum()),
        "image_auroc": image_auroc(labels, scores),
        "pixel_auroc": pixel_auroc(masks, maps),
        "f1_max_oracle": f1_max,
        "f1_max_threshold": f1_thr,
        "at_calibrated_threshold": classification_report(labels, scores, model.threshold),
        "per_defect": per_defect,
        "ms_per_image": 1000 * seconds / len(samples),
        "model_stats": model.stats,
    }
    result["_arrays"] = {"scores": scores, "maps": maps, "images": images, "labels": labels, "samples": samples}
    return result


def save_results(result: dict, out_dir: str | Path, model: PatchCore, n_examples: int = 4) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    arrays = result.pop("_arrays")
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    try:
        _save_figures(arrays, out_dir, model, n_examples)
    except ImportError:
        print("  matplotlib not installed - skipping figures")
    result["_arrays"] = arrays
    return out_dir / "metrics.json"


def _save_figures(arrays: dict, out_dir: Path, model: PatchCore, n: int) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    scores, maps, images, labels, samples = (arrays[k] for k in ("scores", "maps", "images", "labels", "samples"))
    thr = model.threshold
    vmax = thr * 1.25

    def grid(indices, title, fname):
        if len(indices) == 0:
            return
        fig, axes = plt.subplots(2, len(indices), figsize=(3 * len(indices), 6.4), squeeze=False)
        for col, i in enumerate(indices):
            img = to_display(images[i])
            axes[0, col].imshow(img)
            axes[0, col].set_title(f"{samples[i].defect_type}\nscore {scores[i]:.2f}", fontsize=9)
            axes[1, col].imshow(overlay(img, maps[i], model.map_low, vmax))
            verdict = "ANOMALY" if scores[i] >= thr else "OK"
            axes[1, col].set_title(f"pred: {verdict} (thr {thr:.2f})", fontsize=9)
            for ax in axes[:, col]:
                ax.axis("off")
        fig.suptitle(title)
        fig.tight_layout()
        fig.savefig(out_dir / fname, dpi=110)
        plt.close(fig)

    bad = np.where(labels == 1)[0]
    good = np.where(labels == 0)[0]
    grid(bad[np.argsort(-scores[bad])][:n], "Most confident detections", "examples_detections.png")
    grid(bad[np.argsort(scores[bad])][:n], "Hardest defects (lowest scores) - failure analysis", "examples_hardest_defects.png")
    grid(
        good[np.argsort(-scores[good])][:n], "Good parts with highest scores (false-alarm risk)", "examples_false_alarm_risk.png"
    )

    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.hist(scores[good], bins=30, alpha=0.6, label="good")
    ax.hist(scores[bad], bins=30, alpha=0.6, label="defective")
    ax.axvline(thr, color="k", ls="--", label="calibrated threshold")
    ax.set_xlabel("image anomaly score")
    ax.set_ylabel("count")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "score_histogram.png", dpi=110)
    plt.close(fig)
