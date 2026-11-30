"""Read the 32 CAVE scenes (31 PNG bands each) into one float16 cache for fast reuse."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hsr.data import list_scenes, load_scene  # noqa: E402

out = Path(__file__).resolve().parents[1] / "data" / "processed" / "cave_f16.npz"
out.parent.mkdir(parents=True, exist_ok=True)
cubes = {}
for name in list_scenes():
    cubes[name] = load_scene(name).astype(np.float16)
    print(f"{name:28s} max={float(cubes[name].max()):.3f}")
np.savez(out, **cubes)
print(f"saved {len(cubes)} scenes -> {out}")
