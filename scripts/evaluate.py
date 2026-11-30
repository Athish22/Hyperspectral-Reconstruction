"""Evaluate all methods on the held-out CAVE scenes (full 512x512), under two cameras:

  srgb            - the camera the fine-tuned models were trained for
  machine_vision  - a different RGB sensor none of the models saw (generalisation test)

Writes results/metrics.json, results/results.md and caches predictions for the web demo.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hsr.baselines import RegressionRecovery  # noqa: E402
from hsr.data import load_cache  # noqa: E402
from hsr.forward import CAMERAS, make_pair  # noqa: E402
from hsr.metrics import all_metrics  # noqa: E402
from hsr.pretrained import load_pretrained, predict  # noqa: E402
from hsr.splits import TEST_SCENES, train_scenes  # noqa: E402

torch.set_num_threads(8)
RES = ROOT / "results"
(RES / "preds").mkdir(parents=True, exist_ok=True)
cubes = load_cache(ROOT / "data" / "processed" / "cave_f16.npz")
srgb = CAMERAS["srgb"]()

# --- methods -------------------------------------------------------------------------
methods = {}
tr = train_scenes(sorted(cubes))
pairs = [make_pair(cubes[s][::2, ::2].astype(np.float32), srgb) for s in tr]
for name, deg in [("Linear regression", 1), ("Root-poly regression", 2)]:
    reg = RegressionRecovery(degree=deg).fit([p[0] for p in pairs], [p[1] for p in pairs])
    methods[name] = reg.predict
del pairs

def net(model):
    return lambda rgb: predict(model, rgb)

methods["MST++ pretrained (NTIRE)"] = net(load_pretrained("mst_plus_plus"))
for label, f in [("MST++ fine-tuned (sRGB)", "mstpp_srgb.pth"),
                 ("MST++ fine-tuned (camera-randomised)", "mstpp_camrand.pth")]:
    path = ROOT / "models" / "finetuned" / f
    if path.exists():
        m = load_pretrained("mst_plus_plus")
        m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["state_dict"])
        methods[label] = net(m.eval())

# --- evaluation ----------------------------------------------------------------------
results = {}
for cam in CAMERAS:
    resp = CAMERAS[cam]()
    results[cam] = {}
    for mname, fn in methods.items():
        per_scene = {}
        t = time.time()
        for s in TEST_SCENES:
            rgb, tgt, _ = make_pair(cubes[s].astype(np.float32), resp)
            pred = fn(rgb)
            per_scene[s] = all_metrics(pred, tgt)
            if cam == "srgb":
                np.save(RES / "preds" / f"{s}__{mname.replace(' ', '_').replace('/', '')}.npy",
                        pred.astype(np.float16))
        mean = {k: float(np.mean([v[k] for v in per_scene.values()])) for k in next(iter(per_scene.values()))}
        results[cam][mname] = {"mean": mean, "per_scene": per_scene}
        print(f"[{cam:14s}] {mname:38s} MRAE {mean['MRAE']:.3f}  RMSE {mean['RMSE']:.4f}  "
              f"PSNR {mean['PSNR']:.2f}  SAM {mean['SAM']:.2f}   ({time.time() - t:.0f}s)", flush=True)

(RES / "metrics.json").write_text(json.dumps(results, indent=1))
lines = []
for cam, title in [("srgb", "Known camera (sRGB) - the camera models were fine-tuned for"),
                   ("machine_vision", "Unseen camera (machine-vision RGB) - generalisation test")]:
    lines += [f"### {title}", "", "| Method | MRAE ↓ | RMSE ↓ | PSNR (dB) ↑ | SAM (°) ↓ |", "|---|---|---|---|---|"]
    for mname, r in results[cam].items():
        m = r["mean"]
        lines.append(f"| {mname} | {m['MRAE']:.3f} | {m['RMSE']:.4f} | {m['PSNR']:.2f} | {m['SAM']:.2f} |")
    lines.append("")
(RES / "results.md").write_text("\n".join(lines), encoding="utf-8")
print("wrote", RES / "metrics.json", "and", RES / "results.md")
