"""Load NTIRE-2022 pretrained models from the MST++ model zoo (Cai et al., CVPRW 2022).

Code: third_party/MST-plus-plus (MIT). Weights: huggingface.co/CaiYuanhao/MST_pp.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
ARCH_DIR = ROOT / "third_party" / "MST-plus-plus" / "test_develop_code"
WEIGHTS_DIR = ROOT / "models" / "pretrained"

PRETRAINED = {"mst_plus_plus": "MST++", "awan": "AWAN", "hscnn_plus": "HSCNN+"}


def load_pretrained(method: str) -> torch.nn.Module:
    if str(ARCH_DIR) not in sys.path:
        sys.path.insert(0, str(ARCH_DIR))
    # The zoo's model_generator() hard-codes .cuda(), so build the classes directly (CPU-safe).
    import architecture as arch  # noqa: E402  (third-party module)

    classes = {"mst_plus_plus": arch.MST_Plus_Plus, "awan": arch.AWAN, "hscnn_plus": arch.HSCNN_Plus}
    model = classes[method]()
    ckpt = torch.load(WEIGHTS_DIR / f"{method}.pth", map_location="cpu", weights_only=True)
    state = ckpt.get("state_dict", ckpt)
    model.load_state_dict({k.replace("module.", ""): v for k, v in state.items()}, strict=True)
    return model.eval()


@torch.no_grad()
def predict(model: torch.nn.Module, rgb: np.ndarray) -> np.ndarray:
    """rgb (H, W, 3) in [0,1] -> cube (H, W, 31). Uses the zoo's min-max input normalisation."""
    x = (rgb - rgb.min()) / max(rgb.max() - rgb.min(), 1e-8)
    t = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))[None].float()
    h, w = t.shape[-2:]
    pad_h, pad_w = (-h) % 8, (-w) % 8  # MST++ downsamples by 8
    t = torch.nn.functional.pad(t, (0, pad_w, 0, pad_h), mode="reflect")
    out = model(t)[..., :h, :w]
    return out[0].permute(1, 2, 0).clamp_min(0).numpy()
