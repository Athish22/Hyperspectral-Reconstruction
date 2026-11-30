"""CAVE multispectral dataset loader (Yasuma et al., 2010): 32 scenes, 512x512, 31 bands."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

CAVE_ROOT = Path(__file__).resolve().parents[2] / "data" / "raw" / "cave"


def list_scenes(root: Path = CAVE_ROOT) -> list[str]:
    return sorted(p.name.removesuffix("_ms") for p in root.iterdir() if p.is_dir())


def load_scene(name: str, root: Path = CAVE_ROOT) -> np.ndarray:
    """Return an (512, 512, 31) float32 cube scaled to [0, 1]."""
    folder = root / f"{name}_ms"
    if (folder / f"{name}_ms").is_dir():  # the zip nests one level deeper
        folder = folder / f"{name}_ms"
    files = sorted(folder.glob(f"{name}_ms_*.png"))
    if len(files) != 31:
        raise FileNotFoundError(f"{folder}: expected 31 band PNGs, found {len(files)}")
    bands = []
    for f in files:
        a = np.asarray(Image.open(f))
        if a.ndim == 3:  # a few CAVE bands are stored as RGB(A); all channels are equal
            a = a[..., 0]
        scale = 65535.0 if a.dtype == np.uint16 else 255.0
        bands.append(a.astype(np.float32) / scale)
    return np.stack(bands, axis=-1)


def load_cache(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}
