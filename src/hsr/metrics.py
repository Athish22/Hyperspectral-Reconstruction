"""Standard spectral-recovery metrics (NTIRE conventions)."""
from __future__ import annotations

import numpy as np


def mrae(pred: np.ndarray, gt: np.ndarray, eps: float = 1e-3) -> float:
    """Mean relative absolute error; eps avoids blow-up on near-black pixels."""
    return float(np.mean(np.abs(pred - gt) / (gt + eps)))


def rmse(pred: np.ndarray, gt: np.ndarray) -> float:
    return float(np.sqrt(np.mean((pred - gt) ** 2)))


def psnr(pred: np.ndarray, gt: np.ndarray, peak: float = 1.0) -> float:
    mse = np.mean((pred - gt) ** 2)
    return float(10 * np.log10(peak ** 2 / max(mse, 1e-12)))


def sam(pred: np.ndarray, gt: np.ndarray, eps: float = 1e-8) -> float:
    """Spectral angle mapper in degrees, averaged over pixels."""
    p = pred.reshape(-1, pred.shape[-1])
    g = gt.reshape(-1, gt.shape[-1])
    cos = (p * g).sum(1) / (np.linalg.norm(p, axis=1) * np.linalg.norm(g, axis=1) + eps)
    return float(np.degrees(np.arccos(np.clip(cos, -1, 1))).mean())


def all_metrics(pred: np.ndarray, gt: np.ndarray) -> dict[str, float]:
    return {"MRAE": mrae(pred, gt), "RMSE": rmse(pred, gt), "PSNR": psnr(pred, gt), "SAM": sam(pred, gt)}
