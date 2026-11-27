### carpet - backend comparison (batch size 1, CPU)

| Backend | Image AUROC | Pixel AUROC | Recall @thr | FPR @thr | Latency p50 (ms) | p95 (ms) | Embedder size (MB) |
|---|---|---|---|---|---|---|---|
| torch | 0.9880 | 0.9868 | 0.989 | 0.464 | 82 | 114 | - |
| onnx-fp32 | 0.9880 | 0.9868 | 0.989 | 0.464 | 62 | 141 | 99 |
| onnx-int8 | 0.9888 | 0.9873 | 0.989 | 0.464 | 38 | 92 | 25 |
