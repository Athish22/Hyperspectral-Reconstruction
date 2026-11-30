"""Fine-tune pretrained MST++ (NTIRE-2022 weights) on CAVE under a known camera model.

    python scripts/train.py --camera srgb    --steps 3000 --out models/finetuned/mstpp_srgb.pth
    python scripts/train.py --camera random  --steps 3000 --out models/finetuned/mstpp_camrand.pth

--camera srgb   : train for one known sensor response (calibrated-camera scenario)
--camera random : resample a plausible camera response every batch (unknown-sensor robustness)
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hsr.data import load_cache  # noqa: E402
from hsr.forward import CAMERAS, make_pair, random_response  # noqa: E402
from hsr.metrics import all_metrics  # noqa: E402
from hsr.pretrained import load_pretrained, predict  # noqa: E402
from hsr.splits import TEST_SCENES, train_scenes  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--camera", choices=["srgb", "random"], default="srgb")
p.add_argument("--steps", type=int, default=3000)
p.add_argument("--batch", type=int, default=8)
p.add_argument("--patch", type=int, default=64)
p.add_argument("--lr", type=float, default=2e-4)
p.add_argument("--noise", type=float, default=0.005)
p.add_argument("--eval_every", type=int, default=250)
p.add_argument("--out", default="models/finetuned/mstpp_srgb.pth")
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()

torch.manual_seed(args.seed)
torch.set_num_threads(8)
rng = np.random.default_rng(args.seed)
out = ROOT / args.out
out.parent.mkdir(parents=True, exist_ok=True)
log_path = out.with_suffix(".csv")

cubes = load_cache(ROOT / "data" / "processed" / "cave_f16.npz")
train = train_scenes(sorted(cubes))
srgb = CAMERAS["srgb"]()
# exposure scale per (scene, camera) is defined at scene level, like at test time
scene_scale = {s: float((cubes[s][::4, ::4].astype(np.float32) @ srgb).max()) for s in train}


def sample_batch():
    resp = random_response(rng) if args.camera == "random" else srgb
    xs, ys = [], []
    for _ in range(args.batch):
        s = train[rng.integers(len(train))]
        c = cubes[s]
        i, j = rng.integers(0, c.shape[0] - args.patch, 2)
        patch = c[i:i + args.patch, j:j + args.patch].astype(np.float32)
        k = rng.integers(4)  # rot / flip augmentation
        patch = np.rot90(patch, k)
        if rng.random() < 0.5:
            patch = patch[:, ::-1]
        scale = (scene_scale[s] if args.camera == "srgb"
                 else float((c[::8, ::8].astype(np.float32) @ resp).max()))
        scale *= rng.uniform(0.8, 1.25)  # exposure jitter
        rgb, tgt, _ = make_pair(np.ascontiguousarray(patch), resp, scale=scale,
                                noise_std=args.noise, rng=rng)
        xs.append(rgb.transpose(2, 0, 1)), ys.append(tgt.transpose(2, 0, 1))
    return torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys))


def quick_eval(model):
    """Centre 256x256 crops of the held-out scenes under the sRGB camera (fast proxy)."""
    model.eval()
    ms = []
    for s in TEST_SCENES:
        c = cubes[s][128:384, 128:384].astype(np.float32)
        rgb, tgt, _ = make_pair(c, srgb)
        ms.append(all_metrics(predict(model, rgb), tgt))
    model.train()
    return {k: float(np.mean([m[k] for m in ms])) for k in ms[0]}


model = load_pretrained("mst_plus_plus").train()
opt = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.999))
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=1e-6)

best = quick_eval(model)
print(f"step 0 (pretrained) {best}", flush=True)
rows = [{"step": 0, "loss": "", **best}]
best_mrae = best["MRAE"]
t0 = time.time()
for step in range(1, args.steps + 1):
    x, y = sample_batch()
    pred = model(x)
    loss = (torch.abs(pred - y) / (y + 1e-3)).mean()  # MRAE loss, as in NTIRE
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    sched.step()
    if step % 50 == 0:
        el = time.time() - t0
        print(f"step {step}/{args.steps} loss {loss.item():.4f}  {el / step:.2f}s/step  "
              f"eta {el / step * (args.steps - step) / 60:.1f} min", flush=True)
    if step % args.eval_every == 0 or step == args.steps:
        m = quick_eval(model)
        rows.append({"step": step, "loss": loss.item(), **m})
        tag = ""
        if m["MRAE"] < best_mrae:
            best_mrae = m["MRAE"]
            torch.save({"state_dict": model.state_dict(), "args": vars(args), "step": step, "metrics": m}, out)
            tag = "  * saved"
        print(f"eval step {step}: {m}{tag}", flush=True)
        with open(log_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader(), w.writerows(rows)
print(f"done. best MRAE {best_mrae:.4f} -> {out}")
