"""Command-line interface.

anomalydet fit       --category bottle
anomalydet evaluate  --category bottle
anomalydet export    --category bottle
anomalydet benchmark --category bottle
anomalydet predict   --category bottle path/to/image.png
anomalydet report
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from anomalydet.config import PatchCoreConfig
from anomalydet.data import MVTEC_CATEGORIES, list_samples, load_images, split_holdout
from anomalydet.patchcore import THRESHOLD_METHODS, PatchCore, threshold_from_scores


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--category", default="bottle", help=f"MVTec category ({', '.join(MVTEC_CATEGORIES)}) or 'all'")
    p.add_argument("--data", default="data/mvtec_ad", help="MVTec AD root folder")
    p.add_argument("--models", default="models", help="where fitted models are stored")
    p.add_argument("--results", default="results", help="where metrics and figures are written")
    p.add_argument("--batch-size", type=int, default=8)


def _threshold_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--threshold-method", default="meanstd", choices=THRESHOLD_METHODS)
    p.add_argument("--k-std", type=float, default=3.0, help="k for meanstd / robust thresholds")


def _categories(arg: str) -> list[str]:
    return list(MVTEC_CATEGORIES) if arg == "all" else [c.strip() for c in arg.split(",")]


def _load(args, category: str, backend: str) -> PatchCore:
    from anomalydet.backends import make_embedder

    model = PatchCore.load(Path(args.models) / category)
    model.embedder = make_embedder(backend, model.config, args.models, category)
    return model


# ---------------------------------------------------------------- commands
def cmd_fit(args) -> None:
    from anomalydet.backends import make_embedder

    config = PatchCoreConfig(coreset_ratio=args.coreset_ratio, seed=args.seed)
    embedder = None
    for category in _categories(args.category):
        print(f"[fit] {category}")
        fit_s, hold_s = split_holdout(list_samples(args.data, category, "train"), seed=args.seed)
        if embedder is None or args.backend == "onnx-int8":  # INT8 models are per category
            embedder = make_embedder(args.backend, config, args.models, category)
        model = PatchCore(config, embedder).fit(load_images(fit_s, config), batch_size=args.batch_size)
        thr = model.calibrate(
            load_images(hold_s, config), method=args.threshold_method, k_std=args.k_std, batch_size=args.batch_size
        )
        model.stats["fit_backend"] = getattr(embedder, "name", args.backend)
        model.stats["calibration_files"] = [str(s.path) for s in hold_s]
        out = model.save(Path(args.models) / category)
        _print_thresholds(model)
        print(f"  threshold ({args.threshold_method}) {thr:.3f} -> saved to {out}")


def _print_thresholds(model: PatchCore) -> None:
    scores = np.asarray(model.stats["calibration_scores"])
    k = model.stats.get("threshold_k_std", 3.0)
    options = ", ".join(f"{m}={threshold_from_scores(scores, m, k):.3f}" for m in THRESHOLD_METHODS)
    print(f"  calibration scores: min {scores.min():.3f} median {np.median(scores):.3f} max {scores.max():.3f}")
    print(f"  threshold options: {options}")
    files = model.stats.get("calibration_files")
    if files:
        top = np.argsort(-scores)[:3]
        print("  most unusual 'good' calibration images: " + ", ".join(f"{Path(files[i]).name} ({scores[i]:.2f})" for i in top))


def cmd_calibrate(args) -> None:
    """Change the threshold method without re-embedding anything."""
    for category in _categories(args.category):
        model = PatchCore.load(Path(args.models) / category)
        old = model.threshold
        thr = model.set_threshold(args.threshold_method, args.k_std)
        model.save(Path(args.models) / category)
        print(f"[calibrate] {category}")
        _print_thresholds(model)
        print(f"  threshold {old:.3f} -> {thr:.3f} ({args.threshold_method}, k={args.k_std}). Re-run `evaluate`.")


def cmd_evaluate(args) -> None:
    from anomalydet.evaluate import evaluate, save_results

    for category in _categories(args.category):
        print(f"[evaluate] {category} ({args.backend})")
        model = _load(args, category, args.backend)
        result = evaluate(model, args.data, category, args.batch_size)
        path = save_results(result, Path(args.results) / category, model)
        r = result["at_calibrated_threshold"]
        print(
            f"  image AUROC {result['image_auroc']:.4f} | pixel AUROC {result['pixel_auroc']:.4f} | "
            f"recall {r['recall']:.3f} precision {r['precision']:.3f} | {result['ms_per_image']:.0f} ms/img"
        )
        print(f"  -> {path}")


def cmd_export(args) -> None:
    from anomalydet.backends import onnx_paths
    from anomalydet.export import export_onnx, quantize_int8

    for category in _categories(args.category):
        model = PatchCore.load(Path(args.models) / category)
        paths = onnx_paths(args.models, category)
        if not paths["onnx-fp32"].exists() or args.force:
            print("[export] fp32 ONNX (shared by all categories)")
            export_onnx(model.config, paths["onnx-fp32"])
        print(f"[export] INT8 for {category} (calibrated on {args.calib_images} normal images)")
        train = list_samples(args.data, category, "train")
        rng = np.random.default_rng(0)
        pick = rng.choice(len(train), size=min(args.calib_images, len(train)), replace=False)
        quantize_int8(paths["onnx-fp32"], paths["onnx-int8"], load_images([train[i] for i in pick], model.config))


def cmd_benchmark(args) -> None:
    from anomalydet.backends import make_embedder, onnx_paths
    from anomalydet.evaluate import evaluate

    for category in _categories(args.category):
        rows = []
        paths = onnx_paths(args.models, category)
        base = PatchCore.load(Path(args.models) / category)
        if args.refit_bank:  # build the memory bank with the same backend that is used for inference
            fit_s, hold_s = split_holdout(list_samples(args.data, category, "train"), seed=base.config.seed)
            fit_imgs, hold_imgs = load_images(fit_s, base.config), load_images(hold_s, base.config)
        for backend in args.backends.split(","):
            if backend != "torch" and not paths[backend].exists():
                print(f"  skipping {backend}: run `anomalydet export` first")
                continue
            print(f"[benchmark] {category} / {backend}" + (" (memory bank re-fitted)" if args.refit_bank else ""))
            if args.refit_bank:
                model = PatchCore(base.config, make_embedder(backend, base.config, args.models, category))
                model.fit(fit_imgs, batch_size=args.batch_size, verbose=False)
                model.calibrate(
                    hold_imgs,
                    method=base.stats.get("threshold_method", "meanstd"),
                    k_std=base.stats.get("threshold_k_std", 3.0),
                    batch_size=args.batch_size,
                )
            else:
                model = _load(args, category, backend)
            result = evaluate(model, args.data, category, args.batch_size)
            x = result["_arrays"]["images"][0][None]
            for _ in range(3):  # warm-up
                model.predict(list(x), batch_size=1)
            times = []
            for _ in range(args.runs):
                t0 = time.perf_counter()
                model.predict(list(x), batch_size=1)
                times.append((time.perf_counter() - t0) * 1000)
            size = paths[backend].stat().st_size / 1e6 if backend != "torch" else float("nan")
            rep = result["at_calibrated_threshold"]
            rows.append(
                {
                    "backend": backend,
                    "image_auroc": result["image_auroc"],
                    "pixel_auroc": result["pixel_auroc"],
                    "recall_at_thr": rep["recall"],
                    "fpr_at_thr": rep["fp"] / max(rep["fp"] + rep["tn"], 1),
                    "latency_ms_p50": float(np.percentile(times, 50)),
                    "latency_ms_p95": float(np.percentile(times, 95)),
                    "embedder_mb": size,
                }
            )
        out = Path(args.results) / category
        out.mkdir(parents=True, exist_ok=True)
        name = "benchmark_refit" if args.refit_bank else "benchmark"
        (out / f"{name}.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
        md = _benchmark_markdown(category + (" (bank re-fitted per backend)" if args.refit_bank else ""), rows)
        (out / f"{name}.md").write_text(md, encoding="utf-8")
        print(md)


def _benchmark_markdown(category: str, rows: list[dict]) -> str:
    lines = [
        f"### {category} - backend comparison (batch size 1, CPU)\n",
        "| Backend | Image AUROC | Pixel AUROC | Recall @thr | FPR @thr | Latency p50 (ms) | p95 (ms) | Embedder size (MB) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        size = "-" if np.isnan(r["embedder_mb"]) else f"{r['embedder_mb']:.0f}"
        lines.append(
            f"| {r['backend']} | {r['image_auroc']:.4f} | {r['pixel_auroc']:.4f} | {r['recall_at_thr']:.3f} | "
            f"{r['fpr_at_thr']:.3f} | {r['latency_ms_p50']:.0f} | {r['latency_ms_p95']:.0f} | {size} |"
        )
    return "\n".join(lines) + "\n"


def cmd_predict(args) -> None:
    from PIL import Image

    from anomalydet.inference import Predictor
    from anomalydet.preprocessing import load_image

    predictor = Predictor.from_dir(args.models, args.category, args.backend)
    for path in args.images:
        pred = predictor.predict(load_image(path))
        print(json.dumps({"image": str(path), **pred.to_dict()}))
        if args.save_overlay:
            out = Path(path).with_name(Path(path).stem + "_heatmap.png")
            Image.fromarray(pred.overlay).save(out)
            print(f"  overlay -> {out}")


def cmd_report(args) -> None:
    rows = []
    for metrics in sorted(Path(args.results).glob("*/metrics.json")):
        m = json.loads(metrics.read_text(encoding="utf-8"))
        rows.append(m)
    if not rows:
        print("No results yet. Run `anomalydet evaluate` first.")
        return
    lines = [
        "| Category | Image AUROC | Pixel AUROC | Recall @thr | Precision @thr | ms / image |",
        "|---|---|---|---|---|---|",
    ]
    for m in rows:
        r = m["at_calibrated_threshold"]
        lines.append(
            f"| {m['category']} | {m['image_auroc']:.4f} | {m['pixel_auroc']:.4f} | "
            f"{r['recall']:.3f} | {r['precision']:.3f} | {m['ms_per_image']:.0f} |"
        )
    lines.append(
        f"| **mean** | **{np.mean([m['image_auroc'] for m in rows]):.4f}** | "
        f"**{np.nanmean([m['pixel_auroc'] for m in rows]):.4f}** | | | |"
    )
    table = "\n".join(lines) + "\n"
    (Path(args.results) / "summary.md").write_text(table, encoding="utf-8")
    print(table)


# -------------------------------------------------------------------- main
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="anomalydet", description="PatchCore industrial anomaly detection")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("fit", help="build the memory bank and calibrate the threshold")
    _common(p)
    p.add_argument("--coreset-ratio", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--backend", default="torch", choices=["torch", "onnx-fp32", "onnx-int8"])
    _threshold_args(p)
    p.set_defaults(func=cmd_fit)

    p = sub.add_parser("calibrate", help="re-derive the threshold from stored calibration scores")
    _common(p)
    _threshold_args(p)
    p.set_defaults(func=cmd_calibrate)

    p = sub.add_parser("evaluate", help="metrics + figures on the test split")
    _common(p)
    p.add_argument("--backend", default="torch", choices=["torch", "onnx-fp32", "onnx-int8"])
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("export", help="export ONNX fp32 + INT8 embedders")
    _common(p)
    p.add_argument("--calib-images", type=int, default=32)
    p.add_argument("--force", action="store_true", help="re-export fp32 even if it exists")
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("benchmark", help="accuracy and latency per backend")
    _common(p)
    p.add_argument("--backends", default="torch,onnx-fp32,onnx-int8")
    p.add_argument("--runs", type=int, default=20)
    p.add_argument(
        "--refit-bank",
        action="store_true",
        help="re-build the memory bank with each backend instead of reusing the PyTorch one",
    )
    p.set_defaults(func=cmd_benchmark)

    p = sub.add_parser("predict", help="score individual images")
    _common(p)
    p.add_argument("images", nargs="+")
    p.add_argument("--backend", default="auto")
    p.add_argument("--save-overlay", action="store_true")
    p.set_defaults(func=cmd_predict)

    p = sub.add_parser("report", help="aggregate results/*/metrics.json into a markdown table")
    _common(p)
    p.set_defaults(func=cmd_report)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
