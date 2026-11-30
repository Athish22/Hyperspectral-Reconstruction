CPU: Intel64 Family 6 Model 142 Stepping 11, GenuineIntel | 4 threads | median of 10 runs after 2 warm-up | torch 2.10.0+cpu, onnxruntime 1.32.0

| Model | Input | PyTorch .pth (ms) | ONNX Runtime (ms) | Speed-up | Max abs diff |
|---|---|---|---|---|---|
| MST++ pretrained (NTIRE) | 256x256 | 1308 ± 289 | 1098 ± 77 | 1.19x | 8.9e-07 |
| MST++ pretrained (NTIRE) | 512x512 | 3877 ± 218 | 4621 ± 86 | 0.84x | 9.5e-07 |
| MST++ fine-tuned (sRGB) | 256x256 | 1230 ± 111 | 1264 ± 97 | 0.97x | 1.5e-06 |
| MST++ fine-tuned (sRGB) | 512x512 | 4714 ± 589 | 5380 ± 380 | 0.88x | 1.8e-06 |

| Model | .pth size (MB) | .onnx size (MB) |
|---|---|---|
| MST++ pretrained (NTIRE) | 6.6 | 7.1 |
| MST++ fine-tuned (sRGB) | 6.6 | 7.1 |
