"""Build docs/demo.gif from real model predictions - no screen recording needed.

    python scripts/make_demo_gif.py --categories bottle hazelnut screw carpet

Each frame: input image | heat-map overlay, with the verdict and score.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from anomalydet.data import list_samples
from anomalydet.inference import Predictor
from anomalydet.preprocessing import load_image, resize_center_crop

TILE = 320
BAR = 56
GOOD = (34, 139, 34)
BAD = (200, 30, 30)


def _font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def make_frame(image: Image.Image, overlay: Image.Image, title: str, verdict: str, is_anomaly: bool) -> Image.Image:
    frame = Image.new("RGB", (2 * TILE, TILE + BAR), "white")
    frame.paste(image.resize((TILE, TILE)), (0, BAR))
    frame.paste(overlay.resize((TILE, TILE)), (TILE, BAR))
    draw = ImageDraw.Draw(frame)
    draw.rectangle([0, 0, 2 * TILE, BAR], fill=BAD if is_anomaly else GOOD)
    draw.text((12, 8), title, fill="white", font=_font(18))
    draw.text((12, 31), verdict, fill="white", font=_font(16))
    return frame


def pick_samples(data: Path, category: str, per_category: int) -> list:
    samples = list_samples(data, category, "test")
    good = [s for s in samples if s.label == 0][:1]
    bad = []
    for defect in sorted({s.defect_type for s in samples} - {"good"}):
        bad += [s for s in samples if s.defect_type == defect][:1]
    return (good + bad)[:per_category]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--categories", nargs="+", default=["bottle", "hazelnut", "screw", "carpet"])
    ap.add_argument("--data", default="data/mvtec_ad")
    ap.add_argument("--models", default="models")
    ap.add_argument("--backend", default="auto")
    ap.add_argument("--per-category", type=int, default=3)
    ap.add_argument("--ms-per-frame", type=int, default=1400)
    ap.add_argument("--out", default="docs/demo.gif")
    args = ap.parse_args(argv)

    frames = []
    for category in args.categories:
        if not (Path(args.models) / category / "model.json").exists():
            print(f"skipping {category}: no fitted model")
            continue
        predictor = Predictor.from_dir(args.models, category, args.backend)
        cfg = predictor.model.config
        for s in pick_samples(Path(args.data), category, args.per_category):
            img = load_image(s.path)
            pred = predictor.predict(img)
            label = "DEFECT" if pred.is_anomaly else "OK"
            frames.append(
                make_frame(
                    resize_center_crop(img, cfg.resize, cfg.crop),
                    Image.fromarray(pred.overlay),
                    f"{category} / true: {s.defect_type}",
                    f"prediction: {label}   score {pred.score:.1f} (thr {pred.threshold:.1f})   {pred.latency_ms:.0f} ms",
                    pred.is_anomaly,
                )
            )
            print(f"  {category}/{s.defect_type}/{s.path.name}: {label}")
    if not frames:
        raise SystemExit("No frames produced - run `anomalydet fit` first.")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=args.ms_per_frame, loop=0, optimize=True)
    print(f"saved {out} ({len(frames)} frames, {out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
