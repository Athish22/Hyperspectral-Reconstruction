### Known camera (sRGB) - the camera models were fine-tuned for

| Method | MRAE ↓ | RMSE ↓ | PSNR (dB) ↑ | SAM (°) ↓ |
|---|---|---|---|---|
| Linear regression | 0.200 | 0.0271 | 31.56 | 21.63 |
| Root-poly regression | 0.182 | 0.0270 | 31.67 | 20.97 |
| MST++ pretrained (NTIRE) | 0.508 | 0.0861 | 21.79 | 24.99 |
| MST++ fine-tuned (sRGB) | 0.140 | 0.0232 | 32.86 | 9.22 |

### Unseen camera (machine-vision RGB) - generalisation test

| Method | MRAE ↓ | RMSE ↓ | PSNR (dB) ↑ | SAM (°) ↓ |
|---|---|---|---|---|
| Linear regression | 0.239 | 0.0334 | 29.69 | 22.40 |
| Root-poly regression | 0.235 | 0.0335 | 29.66 | 22.03 |
| MST++ pretrained (NTIRE) | 0.446 | 0.0779 | 22.75 | 23.00 |
| MST++ fine-tuned (sRGB) | 0.201 | 0.0308 | 30.38 | 10.74 |
