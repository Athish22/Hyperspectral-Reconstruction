# Camera-aware spectral recovery: RGB → 31-band hyperspectral

A pretrained NTIRE-2022 network (MST++) performs poorly on data from a camera it wasn't trained for.
Fine-tuning it with an **explicit camera forward model** recovers most of the lost accuracy. This
works in about 35 minutes on a laptop CPU, with no GPU.

**Interactive demo:** <!-- add your shared artifact link here --> click any pixel of a held-out scene to compare
ground-truth and recovered spectra, view per-pixel error maps, and step through individual bands.

## Results: 8 held-out CAVE scenes, full 512×512

Recovery is scored up to exposure: input `rgb/s` and target `cube/s` share one scale `s`, since RGB
carries no absolute brightness.

**Known camera (CIE 1931 → linear sRGB); the fine-tuned model was trained for this camera**

| Method | MRAE ↓ | RMSE ↓ | PSNR (dB) ↑ | SAM (°) ↓ |
|---|---|---|---|---|
| Linear regression | 0.200 | 0.0271 | 31.56 | 21.63 |
| Root-polynomial regression | 0.182 | 0.0270 | 31.67 | 20.97 |
| MST++ pretrained (NTIRE 2022 weights) | 0.508 | 0.0861 | 21.79 | 24.99 |
| **MST++ fine-tuned (this repo)** | **0.140** | **0.0232** | **32.86** | **9.22** |

**Unseen camera (generic machine-vision RGB); no model saw this camera during training**

| Method | MRAE ↓ | RMSE ↓ | PSNR (dB) ↑ | SAM (°) ↓ |
|---|---|---|---|---|
| Linear regression | 0.239 | 0.0334 | 29.69 | 22.40 |
| Root-polynomial regression | 0.235 | 0.0335 | 29.66 | 22.03 |
| MST++ pretrained (NTIRE 2022 weights) | 0.446 | 0.0779 | 22.75 | 23.00 |
| **MST++ fine-tuned (this repo)** | **0.201** | **0.0308** | **30.38** | **10.74** |

### Takeaways

1. **Camera mismatch is the main problem.** The same weights get 34.3 dB on their own benchmark and
   21.8 dB here. Fine-tuning with the right forward model brings them to 32.9 dB, and spectral angle
   error drops from 25° to 9°.
2. **Simple regression is a strong PSNR baseline but gets spectral shape wrong.** It sits within
   about 1 dB of the network on PSNR, but its SAM is twice as high. The network recovers
   spectral *shape*, which is what material classification needs.
3. **Fine-tuning keeps most of its gain on a different camera:** 30.4 dB vs 22.8 dB for the pretrained
   model. A natural next step is camera-randomised training (`--camera random`, already implemented).

### Fine-tuning curve (held-out centre crops)

| Step | MRAE | PSNR | SAM |
|---|---|---|---|
| 0 (pretrained) | 0.634 | 17.9 dB | 22.4° |
| 250 | 0.173 | 28.9 dB | 10.6° |
| 500 | 0.159 | 29.5 dB | 10.0° |
| 750 | 0.153 | 30.3 dB | 9.8° |

CPU only (8 threads), batch 8, 64×64 patches, MRAE loss, Adam with a cosine LR schedule. The 1,500-step
run was stopped at step 850 because the laptop ran out of memory. Results use the step-750 checkpoint.

### Inference time: PyTorch `.pth` vs ONNX Runtime

Laptop CPU (Intel i5-8265U, 4 threads), median of 10 runs after 2 warm-ups, batch 1.
Run with `python scripts/benchmark_inference.py`. The ONNX export (opset 17, dynamic H/W) matches
PyTorch to within 2e-6.

| Model | Input | PyTorch (ms) | ONNX Runtime (ms) |
|---|---|---|---|
| MST++ pretrained | 256×256 | 1308 ± 289 | 1098 ± 77 |
| MST++ pretrained | 512×512 | 3877 ± 218 | 4621 ± 86 |
| MST++ fine-tuned | 256×256 | 1230 ± 111 | 1264 ± 97 |
| MST++ fine-tuned | 512×512 | 4714 ± 589 | 5380 ± 380 |

Both checkpoints use the same architecture, so their differences are measurement noise. On this CPU
ONNX Runtime is about as fast as PyTorch. ONNX is useful here for **portability**: the same 7 MB
`.onnx` file runs from C++/C# camera software and can be passed to TensorRT, OpenVINO or DirectML
without Python.

## Method

- **Data:** [CAVE](https://www.cs.columbia.edu/CAVE/databases/multispectral/) (Yasuma et al. 2010).
  32 scenes, 400–700 nm in 10 nm steps. Fixed split: 24 train / 8 test (`src/hsr/splits.py`).
- **Forward model** (`src/hsr/forward.py`): `rgb = cube · S / s`, where `S` is a 31×3 camera spectral
  response. Swapping in a measured sensor response is a one-line change. Training adds
  signal-dependent noise and ±25% exposure jitter.
- **Network:** MST++ (Cai et al., CVPRW 2022, NTIRE 2022 spectral-recovery winner, 1.6 M params),
  initialised from the authors' released weights.
- **Baselines:** per-pixel linear and root-polynomial regression (Lin & Finlayson 2017).
- **Metrics:** MRAE, RMSE, PSNR, SAM (`src/hsr/metrics.py`).

## Reproduce

```bash
pip install -r requirements.txt
python scripts/setup_assets.py      # CAVE (~400 MB), MST++ code, pretrained weights
python scripts/prepare_cave.py      # float16 cache
python scripts/train.py --camera srgb --steps 1500 --out models/finetuned/mstpp_srgb.pth
python scripts/evaluate.py          # results/metrics.json, results/results.md
python scripts/export_web.py        # data for web/index.html
```

## Layout

```
src/hsr/      forward model, data loader, metrics, baselines, pretrained-model wrapper
scripts/      setup, data prep, training, evaluation, web export
models/       fine-tuned checkpoint + training log
results/      metrics (json + markdown)
web/          interactive demo page and its data
```

## Limitations and next steps

- CAVE is small, indoor-only and uses a single illuminant, and the RGB images are simulated.
- Next steps: measured sensor responses, illuminant randomisation, a re-projection consistency loss
  (`‖S·ĉ − rgb‖`), and validation against spectrometer measurements.
- For snapshot hyperspectral cameras, the same forward-model-first approach carries over to
  pan-sharpening and to fusing a low-resolution spectral cube with a high-resolution panchromatic image.

## Credits

MST++ code and weights: [caiyuanhao1998/MST-plus-plus](https://github.com/caiyuanhao1998/MST-plus-plus)
(MIT), downloaded at setup and not vendored. CAVE dataset: Columbia University.
