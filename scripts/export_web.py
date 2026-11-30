"""Pack results into small files for the interactive web demo (web/).

Per held-out scene -> web/data/<scene>.json (base64 of uint8 bytes; artifacts don't serve raw binaries):
    [GRID*GRID*31] ground truth, then one block per method, spectra on a GRIDxGRID grid
    [EMAP*EMAP]    per-pixel mean relative error for each method (0..1 -> 0..255)
plus web/data/<scene>.png (sRGB preview) and web/data/manifest.json (layout + metrics).
"""
import base64
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hsr.data import load_cache  # noqa: E402
from hsr.forward import CAMERAS, WAVELENGTHS, make_pair, render_rgb  # noqa: E402
from hsr.splits import TEST_SCENES  # noqa: E402

GRID, EMAP, PREVIEW = 64, 128, 256
OUT = ROOT / "web" / "data"
OUT.mkdir(parents=True, exist_ok=True)
metrics = json.loads((ROOT / "results" / "metrics.json").read_text())
WANT = ["Root-poly regression", "MST++ pretrained (NTIRE)", "MST++ fine-tuned (sRGB)",
        "MST++ fine-tuned (camera-randomised)"]
methods = [m for m in WANT if m in metrics["srgb"]]
cubes = load_cache(ROOT / "data" / "processed" / "cave_f16.npz")
srgb = CAMERAS["srgb"]()


def pool(a, n):
    f = a.shape[0] // n
    return a.reshape(n, f, n, f, *a.shape[2:]).mean(axis=(1, 3))


scenes = []
for s in TEST_SCENES:
    _, gt, _ = make_pair(cubes[s].astype(np.float32), srgb)
    preds = [np.load(ROOT / "results" / "preds" / f"{s}__{m.replace(' ', '_').replace('/', '')}.npy")
             .astype(np.float32) for m in methods]
    vmax = float(np.percentile(pool(gt, GRID), 99.9)) * 1.15
    q = lambda a: np.clip(np.round(a / vmax * 255), 0, 255).astype(np.uint8)  # noqa: E731
    blocks = [q(pool(gt, GRID))] + [q(pool(p, GRID)) for p in preds]
    for p in preds:
        err = np.abs(p - gt).mean(-1) / (gt.mean(-1) + 1e-2)
        blocks.append(np.clip(np.round(pool(err, EMAP) * 255), 0, 255).astype(np.uint8))
    (OUT / f"{s}.json").write_text(json.dumps({"b64": base64.b64encode(b"".join(b.tobytes() for b in blocks)).decode()}))
    prev = render_rgb(pool(cubes[s].astype(np.float32), PREVIEW), srgb, gamma=True)
    Image.fromarray((prev * 255).astype(np.uint8)).save(OUT / f"{s}.png", optimize=True)
    scenes.append({"name": s, "vmax": vmax,
                   "metrics": {m: metrics["srgb"][m]["per_scene"][s] for m in methods}})
    print(s, f"{sum(b.nbytes for b in blocks) / 1e3:.0f} kB")

curves = {}
for tag, f in [("sRGB", "mstpp_srgb.csv"), ("camera-randomised", "mstpp_camrand.csv")]:
    path = ROOT / "models" / "finetuned" / f
    if path.exists():
        with open(path) as fh:
            curves[tag] = [{k: float(v) if v else None for k, v in r.items()} for r in csv.DictReader(fh)]

manifest = {"grid": GRID, "emap": EMAP, "bands": len(WAVELENGTHS), "wavelengths": WAVELENGTHS.tolist(),
            "methods": methods, "scenes": scenes, "summary": metrics, "curves": curves,
            "cameras": {c: CAMERAS[c]().round(5).tolist() for c in CAMERAS}}
(OUT / "manifest.json").write_text(json.dumps(manifest))
print("wrote", OUT)
