### screw (bank re-fitted per backend) - backend comparison (batch size 1, CPU)

| Backend | Image AUROC | Pixel AUROC | Recall @thr | FPR @thr | Latency p50 (ms) | p95 (ms) | Embedder size (MB) |
|---|---|---|---|---|---|---|---|
| torch | 0.9621 | 0.9814 | 0.731 | 0.049 | 82 | 129 | - |
| onnx-fp32 | 0.9617 | 0.9822 | 0.714 | 0.049 | 67 | 70 | 99 |
| onnx-int8 | 0.9500 | 0.9739 | 0.622 | 0.000 | 40 | 45 | 25 |
