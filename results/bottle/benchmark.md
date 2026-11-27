### bottle - backend comparison (batch size 1, CPU)

| Backend | Image AUROC | Pixel AUROC | Recall @thr | FPR @thr | Latency p50 (ms) | p95 (ms) | Embedder size (MB) |
|---|---|---|---|---|---|---|---|
| torch | 1.0000 | 0.9836 | 1.000 | 0.000 | 65 | 77 | - |
| onnx-fp32 | 1.0000 | 0.9836 | 1.000 | 0.000 | 44 | 56 | 99 |
| onnx-int8 | 1.0000 | 0.9828 | 1.000 | 0.000 | 28 | 30 | 25 |
