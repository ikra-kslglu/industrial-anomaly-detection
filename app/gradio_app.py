"""Interactive demo: upload a part image, get a verdict and a defect heat-map.

python app/gradio_app.py
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import gradio as gr
from PIL import Image

from anomalydet.inference import Predictor

MODELS_DIR = Path(os.environ.get("MODELS_DIR", "models"))
DATA_DIR = Path(os.environ.get("DATA_DIR", "data/mvtec_ad"))
CATEGORIES = sorted(p.parent.name for p in MODELS_DIR.glob("*/model.json"))


@lru_cache(maxsize=16)
def predictor(category: str, backend: str) -> Predictor:
    return Predictor.from_dir(MODELS_DIR, category, backend)


def run(image: Image.Image | None, category: str, backend: str):
    if image is None:
        return None, "Upload an image first."
    pred = predictor(category, backend).predict(image)
    verdict = "🔴 **DEFECT DETECTED**" if pred.is_anomaly else "🟢 **OK**"
    text = (
        f"{verdict}\n\n| | |\n|---|---|\n| Anomaly score | {pred.score:.3f} |\n"
        f"| Threshold | {pred.threshold:.3f} |\n| Latency | {pred.latency_ms:.0f} ms ({backend}) |"
    )
    return Image.fromarray(pred.overlay), text


def examples() -> list[list]:
    out = []
    for cat in CATEGORIES:
        test = DATA_DIR / cat / "test"
        for defect in ("good", *sorted(p.name for p in test.glob("*") if p.name != "good")[:2]):
            imgs = sorted((test / defect).glob("*.png"))[:1]
            out += [[str(i), cat] for i in imgs]
    return out


with gr.Blocks(title="Industrial Anomaly Detection") as demo:
    gr.Markdown(
        "# 🏭 Industrial Visual Anomaly Detection\n"
        "PatchCore trained **only on defect-free parts** - it flags anything that looks unlike them "
        "and shows *where* with a heat-map."
    )
    if not CATEGORIES:
        gr.Markdown("⚠️ No fitted models found in `models/`. Run `anomalydet fit --category bottle` first.")
    with gr.Row():
        with gr.Column():
            inp = gr.Image(type="pil", label="Part image")
            cat = gr.Dropdown(CATEGORIES, value=CATEGORIES[0] if CATEGORIES else None, label="Product type")
            backend = gr.Radio(["auto", "torch", "onnx-fp32", "onnx-int8"], value="auto", label="Inference backend")
            btn = gr.Button("Inspect", variant="primary")
        with gr.Column():
            out_img = gr.Image(label="Anomaly heat-map")
            out_txt = gr.Markdown()
    btn.click(run, [inp, cat, backend], [out_img, out_txt])
    if CATEGORIES and DATA_DIR.exists():
        gr.Examples(examples(), [inp, cat])

if __name__ == "__main__":
    demo.launch()
