### hazelnut - backend comparison (batch size 1, CPU)

| Backend | Image AUROC | Pixel AUROC | Recall @thr | FPR @thr | Latency p50 (ms) | p95 (ms) | Embedder size (MB) |
|---|---|---|---|---|---|---|---|
| torch | 1.0000 | 0.9850 | 1.000 | 0.000 | 77 | 164 | - |
| onnx-fp32 | 1.0000 | 0.9850 | 1.000 | 0.000 | 60 | 151 | 99 |
| onnx-int8 | 1.0000 | 0.9851 | 1.000 | 0.000 | 40 | 120 | 25 |
