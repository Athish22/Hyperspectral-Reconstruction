"""Inference latency: PyTorch (.pth) vs ONNX Runtime, for the pretrained and fine-tuned MST++.

    python scripts/benchmark_inference.py [--threads 4] [--runs 10]

Exports each checkpoint to models/onnx/<name>.onnx (dynamic H/W, multiples of 8), checks the ONNX
output against PyTorch, then times both backends on the same CPU threads.
Writes results/inference_timing.json and results/inference_timing.md.
"""
import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hsr.pretrained import load_pretrained  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--threads", type=int, default=4)
p.add_argument("--runs", type=int, default=10)
p.add_argument("--warmup", type=int, default=2)
p.add_argument("--sizes", type=int, nargs="+", default=[256, 512])
args = p.parse_args()

torch.set_num_threads(args.threads)
ONNX_DIR = ROOT / "models" / "onnx"
ONNX_DIR.mkdir(parents=True, exist_ok=True)

CHECKPOINTS = {
    "MST++ pretrained (NTIRE)": ("mst_plus_plus_pretrained", None),
    "MST++ fine-tuned (sRGB)": ("mst_plus_plus_finetuned_srgb", ROOT / "models" / "finetuned" / "mstpp_srgb.pth"),
}


def load(ckpt):
    m = load_pretrained("mst_plus_plus")
    if ckpt is not None:
        m.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True)["state_dict"])
    return m.eval()


def timeit(fn, x):
    for _ in range(args.warmup):
        fn(x)
    ts = []
    for _ in range(args.runs):
        t = time.perf_counter()
        fn(x)
        ts.append((time.perf_counter() - t) * 1000)
    return {"mean_ms": statistics.mean(ts), "median_ms": statistics.median(ts),
            "std_ms": statistics.stdev(ts) if len(ts) > 1 else 0.0, "min_ms": min(ts)}


rng = np.random.default_rng(0)
results = {"cpu": platform.processor(), "threads": args.threads, "runs": args.runs,
           "torch": torch.__version__, "onnxruntime": ort.__version__, "models": {}}

for label, (stem, ckpt) in CHECKPOINTS.items():
    model = load(ckpt)
    pth_size = (ckpt or ROOT / "models" / "pretrained" / "mst_plus_plus.pth").stat().st_size
    onnx_path = ONNX_DIR / f"{stem}.onnx"
    dummy = torch.rand(1, 3, 256, 256)
    torch.onnx.export(model, dummy, str(onnx_path), opset_version=17, dynamo=False,
                      input_names=["rgb"], output_names=["cube"],
                      dynamic_axes={"rgb": {2: "height", 3: "width"}, "cube": {2: "height", 3: "width"}})
    so = ort.SessionOptions()
    so.intra_op_num_threads = args.threads
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])

    entry = {"pth_MB": pth_size / 1e6, "onnx_MB": onnx_path.stat().st_size / 1e6, "sizes": {}}
    for s in args.sizes:
        x = rng.random((1, 3, s, s), dtype=np.float32)
        with torch.no_grad():
            ref = model(torch.from_numpy(x)).numpy()
        out = sess.run(None, {"rgb": x})[0]
        diff = float(np.abs(out - ref).max())

        def run_torch(a):
            with torch.no_grad():
                return model(torch.from_numpy(a))

        t_pt = timeit(run_torch, x)
        t_ox = timeit(lambda a: sess.run(None, {"rgb": a}), x)
        entry["sizes"][s] = {"pytorch": t_pt, "onnx": t_ox, "max_abs_diff": diff,
                             "speedup": t_pt["median_ms"] / t_ox["median_ms"]}
        print(f"{label:28s} {s}x{s}  PyTorch {t_pt['median_ms']:7.0f} ms   ONNX {t_ox['median_ms']:7.0f} ms   "
              f"speedup x{entry['sizes'][s]['speedup']:.2f}   max|diff| {diff:.2e}", flush=True)
    results["models"][label] = entry
    del model, sess

out = ROOT / "results"
(out / "inference_timing.json").write_text(json.dumps(results, indent=1))
lines = [f"CPU: {results['cpu']} | {args.threads} threads | median of {args.runs} runs after {args.warmup} warm-up | "
         f"torch {results['torch']}, onnxruntime {results['onnxruntime']}", "",
         "| Model | Input | PyTorch .pth (ms) | ONNX Runtime (ms) | Speed-up | Max abs diff |", "|---|---|---|---|---|---|"]
for label, e in results["models"].items():
    for s, r in e["sizes"].items():
        lines.append(f"| {label} | {s}x{s} | {r['pytorch']['median_ms']:.0f} ± {r['pytorch']['std_ms']:.0f} | "
                     f"{r['onnx']['median_ms']:.0f} ± {r['onnx']['std_ms']:.0f} | {r['speedup']:.2f}x | {r['max_abs_diff']:.1e} |")
lines += ["", "| Model | .pth size (MB) | .onnx size (MB) |", "|---|---|---|"]
lines += [f"| {k} | {e['pth_MB']:.1f} | {e['onnx_MB']:.1f} |" for k, e in results["models"].items()]
(out / "inference_timing.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("wrote", out / "inference_timing.md")
