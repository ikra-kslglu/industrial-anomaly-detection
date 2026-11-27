# 🏭 Industrial Visual Anomaly Detection

**Find defects on production-line images using a model that has only ever seen _good_ parts.**
PatchCore implemented from scratch, evaluated on MVTec AD, exported to ONNX / INT8 for CPU and edge inference,
and served through a REST API and an interactive demo.

[![CI](https://github.com/<ikra-kslglu/industrial-anomaly-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/<ikra-kslglu/industrial-anomaly-detection/actions)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

<!-- Replace with a GIF of the Gradio demo: input image -> heat-map -->

![demo](docs/demo.gif)

## Why this problem

In real factories defective samples are **rare, diverse and expensive to label** - a new scratch type can
appear tomorrow. A supervised detector can only find the defect types it was trained on. This project
instead learns what _normal_ looks like and flags any deviation, then shows _where_ it is with a pixel-level
heat-map, so an operator can verify the decision.

## Results

Four MVTec AD categories chosen to cover different difficulty profiles: a rigid object (**bottle**),
a natural object (**hazelnut**), a texture (**carpet**) and the dataset's hardest category, small
randomly-rotated parts (**screw**). CPU only, 1% coreset, threshold calibrated on held-out _good_ images.

| Category | Image AUROC | Pixel AUROC | Recall @ calibrated thr | Precision @ calibrated thr | Best possible F1\* |
| -------- | ----------- | ----------- | ----------------------- | -------------------------- | ------------------ |
| bottle   | 1.000       | 0.984       | 1.000 (63/63)           | 1.000                      | 1.000              |
| hazelnut | 1.000       | 0.985       | 1.000 (70/70)           | 1.000                      | 1.000              |
| carpet   | 0.988       | 0.987       | 0.989 (88/89)           | 0.871                      | 0.983              |
| screw    | 0.962       | 0.981       | 0.731 (87/119)          | 0.978                      | 0.963              |
| **mean** | **0.988**   | **0.984**   |                         |                            |                    |

\* F1 at the best threshold chosen _on the test set_: an upper bound for reference, never used to set the
threshold. Fitting takes 20-35 s per category on a laptop CPU (embedding + coreset); no GPU, no training loop.

**Deployment: same model, three runtimes** (CPU, batch size 1, p50 latency incl. nearest-neighbour search,
mean over the four categories; per-category tables in `results/<category>/benchmark.md`):

| Backend                                 | Latency p50             | Embedder size          | Image AUROC change                                   |
| --------------------------------------- | ----------------------- | ---------------------- | ---------------------------------------------------- |
| PyTorch fp32                            | 78 ms                   | -                      | reference                                            |
| ONNX Runtime fp32                       | 59 ms (1.3x faster)     | 99 MB                  | identical on all 4                                   |
| ONNX Runtime INT8 (static, per-channel) | 37 ms (**2.1x faster**) | 25 MB (**4x smaller**) | within ±0.001 on 3 of 4, **0.962 -> 0.664 on screw** |

## What I learned (failure analysis)

**1. The threshold, not the features, is the weak point.** Image AUROC is ≥ 0.96 everywhere, yet the
operating point varies a lot between categories:

- _carpet_: 13 of 28 good test images trigger a false alarm. The held-out training images used for
  calibration are very uniform (score std 0.32), while good **test** images vary more (scores 11.2-14.7), so
  `mean + 3·std` lands too low. The calibration set did not capture the real variability of "normal".
- _screw_: the opposite: recall drops to 0.73, mostly on `thread_side` defects (48% detected).

![carpet false alarms](results/carpet/examples_false_alarm_risk.png)

In production this is exactly where effort would go: a larger and more diverse calibration set,
per-product review of the threshold, and monitoring of the false-alarm rate. Tuning it on the test set
would hide the problem, so it was not done.

**2. A "safe" threshold rule backfired.** My first version used `max(mean + 3·std, max calibration score)`
to avoid an over-tight threshold with few calibration images (that rule came from a failing synthetic unit
test). On bottle, one unusual _good_ training image scored 17.2 and pulled the threshold up from 16.0 to 17.2,
which **missed 2 contamination defects** whose heat-maps were correct. Switching to plain `mean + 3·std` gave
63/63 detected with 0 false alarms. The threshold method is now configurable (`meanstd`, `robust` median/MAD,
`max`), and the calibration scores are stored so it can be changed without re-embedding
(`anomalydet calibrate`).

**3. Screw: tiny defects vs. background texture.** The missed screw defects are a few pixels wide on the
thread, while the heat-maps also light up the grainy background. Normal background variation is therefore
about as "anomalous" as the defect.

![screw hardest defects](results/screw/examples_hardest_defects.png)

Likely fixes: a foreground mask, higher input resolution (224 px loses thread detail), or orientation
normalisation.

**4. INT8 is free on 3 categories and breaks 1.** On screw the gap between normal and defective scores is
smallest (calibration std 0.43), so quantisation noise in the features is enough to swamp it. The memory bank
was also built from fp32 features, so INT8 queries are compared against a slightly different feature space.
Experiment to separate the two effects: `anomalydet benchmark --category screw --refit-bank` rebuilds the bank
with each backend's own features (`results/screw/benchmark_refit.md`).

## How it works

```
 train (good images only)                         inference
 ────────────────────────                         ─────────
 image ─► WideResNet-50 (ImageNet, frozen)         image ─► same backbone ─► patch embeddings
          layer2 + layer3 features                                            │
          3x3 local average pooling                                           ▼
          concat ─► 1536-d vector per patch        nearest neighbour in memory bank (L2)
                       │                                                      │
                       ▼                                                      ▼
          greedy k-center coreset (1%)            patch scores ─► upsample + Gaussian blur ─► heat-map
                       │                                       └► max ─► image score ─► OK / DEFECT
                       ▼
                 memory bank
```

1. **Patch features** - mid-level CNN features carry local texture and shape information without being
   biased towards ImageNet classes; local average pooling adds neighbourhood context.
2. **Coreset subsampling** - a greedy k-center selection keeps ~1% of the patches while covering the whole
   feature distribution, making the search 100x cheaper (implemented in `sampling.py`, distances computed on
   a 128-d random projection).
3. **Scoring** - a patch's distance to its nearest normal patch is its anomaly score; the image score is the
   maximum over patches.
4. **Threshold calibration without defects** - 10% of the good training images are held out and the
   threshold is set from their score distribution only, the way a system is commissioned in a factory
   before any defect has been collected.

No training loop and no GPU are needed: fitting a category takes a few minutes on a laptop CPU.

## Project structure

```
src/anomalydet/
  patchcore.py      # the algorithm: fit / calibrate / predict / save / load (pure NumPy)
  sampling.py       # greedy k-center coreset + random projection
  knn.py            # batched exact nearest-neighbour search
  backends.py       # feature extractors: PyTorch, ONNX fp32, ONNX INT8 (interchangeable)
  export.py         # ONNX export with numerical check, static INT8 quantisation
  evaluate.py       # metrics + failure-analysis figures
  inference.py      # single-image Predictor shared by CLI, API and demo
  cli.py            # anomalydet fit | evaluate | export | benchmark | predict | report
app/
  api.py            # FastAPI service
  gradio_app.py     # interactive demo
tests/              # run in CI with a tiny fake embedder - no torch, no dataset
```

The algorithm only depends on an `Embedder` callable `(B,3,H,W) -> (B,h,w,D)`. That design choice is what
lets the same code run on PyTorch, ONNX or INT8, and lets the whole pipeline be unit-tested in seconds.

## Quick start

```bash
pip install -e ".[torch,app,dev]"

# 1. Data: download MVTec AD from https://www.mvtec.com/company/research/datasets/mvtec-ad
#    and extract it to data/mvtec_ad/  (licence CC BY-NC-SA 4.0 - not redistributed here)

# 2. Fit, evaluate, export, benchmark
anomalydet fit       --category bottle
anomalydet evaluate  --category bottle
anomalydet export    --category bottle
anomalydet benchmark --category bottle
anomalydet report                      # -> results/summary.md
anomalydet calibrate --category bottle --threshold-method robust   # change threshold, no re-embedding

# or everything at once on Windows:
scripts\run_all.bat bottle screw hazelnut carpet

# 3. Serve
python app/gradio_app.py               # interactive demo
uvicorn app.api:app --port 8000        # REST API
curl -F "file=@data/mvtec_ad/bottle/test/broken_large/000.png" "http://localhost:8000/predict?category=bottle"

# Docker (ONNX Runtime only, no PyTorch in the image)
docker build -t anomalydet-api . && docker run -p 8000:8000 anomalydet-api
```

Run `anomalydet fit --category all` to process all 15 categories.

## Tests

```bash
pytest -q
```

## Limitations and next steps

- Evaluated on 4 of the 15 MVTec AD categories; `anomalydet fit --category all` runs the rest.
- Threshold calibration from ~20-40 normal images is the biggest gap to production (see above).
- Screw-type parts would need a foreground mask or higher resolution.
- One model per product type; exact nearest-neighbour search is fine for 1% coresets, but FAISS would be
  needed for much larger memory banks.
- The PRO metric and the paper's image-score re-weighting are not implemented.

## References

- K. Roth et al., _Towards Total Recall in Industrial Anomaly Detection_, CVPR 2022.
- P. Bergmann et al., _MVTec AD - A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection_, CVPR 2019.
