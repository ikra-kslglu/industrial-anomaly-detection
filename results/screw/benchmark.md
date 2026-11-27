### screw - backend comparison (batch size 1, CPU)

| Backend | Image AUROC | Pixel AUROC | Recall @thr | FPR @thr | Latency p50 (ms) | p95 (ms) | Embedder size (MB) |
|---|---|---|---|---|---|---|---|
| torch | 0.9621 | 0.9814 | 0.731 | 0.049 | 88 | 151 | - |
| onnx-fp32 | 0.9621 | 0.9814 | 0.731 | 0.049 | 70 | 145 | 99 |
| onnx-int8 | 0.6643 | 0.8562 | 0.966 | 1.000 | 43 | 103 | 25 |
