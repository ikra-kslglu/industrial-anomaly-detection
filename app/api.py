"""REST API for the anomaly detector.

uvicorn app.api:app --port 8000
curl -F "file=@part.png" "http://localhost:8000/predict?category=bottle"
"""

from __future__ import annotations

import base64
import io
import os
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import RedirectResponse
from PIL import Image, UnidentifiedImageError

from anomalydet.inference import Predictor

MODELS_DIR = Path(os.environ.get("MODELS_DIR", "models"))
BACKEND = os.environ.get("BACKEND", "auto")

app = FastAPI(title="Industrial Anomaly Detection API", version="0.1.0")


def available_categories() -> list[str]:
    return sorted(p.parent.name for p in MODELS_DIR.glob("*/model.json"))


@lru_cache(maxsize=16)
def get_predictor(category: str) -> Predictor:
    return Predictor.from_dir(MODELS_DIR, category, BACKEND)


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    """The API has no web page of its own: send browsers to the interactive docs."""
    return RedirectResponse(url="/docs")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "categories": available_categories(), "backend": BACKEND}


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    category: str = Query("bottle"),
    include_heatmap: bool = Query(True),
) -> dict:
    if category not in available_categories():
        raise HTTPException(404, f"No model for '{category}'. Available: {available_categories()}")
    try:
        image = Image.open(io.BytesIO(await file.read())).convert("RGB")
    except UnidentifiedImageError as exc:
        raise HTTPException(400, "Uploaded file is not a readable image.") from exc

    pred = get_predictor(category).predict(image)
    body = {"category": category, **pred.to_dict()}
    if include_heatmap:
        buf = io.BytesIO()
        Image.fromarray(pred.overlay).save(buf, format="PNG")
        body["heatmap_png_base64"] = base64.b64encode(buf.getvalue()).decode()
    return body
