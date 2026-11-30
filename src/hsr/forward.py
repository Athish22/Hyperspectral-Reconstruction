"""Forward model: hyperspectral cube -> RGB image.

Spectral recovery is only as good as our model of how the RGB was formed, so this
module makes the image-formation step explicit and swappable:

    rgb = f( S^T @ (illuminant * reflectance) ) + noise

The default camera response is the CIE 1931 2-degree observer (multi-lobe analytic
fit from Wyman, Sloan & Shirley, JCGT 2013) mapped to linear sRGB. Swapping in a
measured camera spectral sensitivity (e.g. a Cubert pan channel or a machine-vision
RGB sensor) only requires a (31, 3) matrix.
"""
from __future__ import annotations

import numpy as np

WAVELENGTHS = np.arange(400, 701, 10, dtype=np.float64)  # 31 bands, CAVE / NTIRE grid


def _g(x, mu, s1, s2):
    s = np.where(x < mu, s1, s2)
    return np.exp(-0.5 * ((x - mu) / s) ** 2)


def cie1931_cmf(wl: np.ndarray = WAVELENGTHS) -> np.ndarray:
    """CIE 1931 colour-matching functions, shape (len(wl), 3) -> x̄, ȳ, z̄."""
    x = (1.056 * _g(wl, 599.8, 37.9, 31.0) + 0.362 * _g(wl, 442.0, 16.0, 26.7)
         - 0.065 * _g(wl, 501.1, 20.4, 26.2))
    y = 0.821 * _g(wl, 568.8, 46.9, 40.5) + 0.286 * _g(wl, 530.9, 16.3, 31.1)
    z = 1.217 * _g(wl, 437.0, 11.8, 36.0) + 0.681 * _g(wl, 459.0, 26.0, 13.8)
    return np.stack([x, y, z], axis=1)


XYZ_TO_LINEAR_SRGB = np.array([
    [3.2406, -1.5372, -0.4986],
    [-0.9689, 1.8758, 0.0415],
    [0.0557, -0.2040, 1.0570],
])


def srgb_response(wl: np.ndarray = WAVELENGTHS) -> np.ndarray:
    """Effective (bands, 3) linear-sRGB spectral response, white-balanced to equal energy."""
    resp = cie1931_cmf(wl) @ XYZ_TO_LINEAR_SRGB.T
    return resp / resp.sum(axis=0, keepdims=True)


def gaussian_camera_response(centers=(610, 540, 460), widths=(35, 35, 30),
                             wl: np.ndarray = WAVELENGTHS) -> np.ndarray:
    """A generic non-negative 'machine vision' RGB response; useful for testing robustness
    to a camera the network was not trained for."""
    resp = np.stack([np.exp(-0.5 * ((wl - c) / w) ** 2) for c, w in zip(centers, widths)], 1)
    return resp / resp.sum(axis=0, keepdims=True)


CAMERAS = {
    "srgb": srgb_response,                                   # CIE 1931 observer -> linear sRGB
    "machine_vision": lambda: gaussian_camera_response(),    # generic RGB sensor, unseen in training
}


def random_response(rng: np.random.Generator) -> np.ndarray:
    """Sample a plausible RGB camera: jittered Gaussian lobes, optionally blended with sRGB.
    Used for camera-randomised training (robustness to unknown sensors)."""
    centers = np.array([610, 540, 460]) + rng.uniform(-20, 20, 3)
    widths = rng.uniform(22, 50, 3)
    resp = gaussian_camera_response(centers, widths)
    a = rng.uniform(0, 1)
    resp = a * resp + (1 - a) * np.clip(srgb_response(), 0, None)
    return resp / resp.sum(axis=0, keepdims=True)


def make_pair(cube: np.ndarray, response: np.ndarray, scale: float | None = None,
              noise_std: float = 0.0, rng: np.random.Generator | None = None):
    """Exposure-normalised training/eval pair.

    RGB carries no absolute exposure, so recovery is defined up to a global scale s:
        input  = (cube @ response) / s      (max ~ 1)
        target = cube / s
    Returns (rgb, target, s). Pass `scale` to reuse a scene-level s for a crop.
    """
    rgb = cube @ response.astype(cube.dtype)
    s = float(rgb.max()) if scale is None else scale
    s = max(s, 1e-6)
    rgb = rgb / s
    if noise_std > 0:  # shot-noise-like, signal dependent
        rng = rng or np.random.default_rng()
        rgb = rgb + rng.normal(0, noise_std, rgb.shape).astype(rgb.dtype) * np.sqrt(np.clip(rgb, 1e-6, None))
    return np.clip(rgb, 0, None).astype(np.float32), (cube / s).astype(np.float32), s


def render_rgb(cube: np.ndarray, response: np.ndarray | None = None, *, gamma: bool = False,
               noise_std: float = 0.0, rng: np.random.Generator | None = None) -> np.ndarray:
    """Project an (H, W, 31) cube in [0,1] to an (H, W, 3) RGB image in [0,1]."""
    response = srgb_response() if response is None else response
    rgb = np.clip(cube @ response, 0.0, None)
    if noise_std > 0:
        rng = rng or np.random.default_rng(0)
        rgb = rgb + rng.normal(0.0, noise_std, rgb.shape) * np.sqrt(np.maximum(rgb, 1e-6))
        rgb = np.clip(rgb, 0.0, None)
    rgb = np.clip(rgb / max(np.percentile(rgb, 99.9), 1e-8), 0.0, 1.0)
    if gamma:
        rgb = np.where(rgb <= 0.0031308, 12.92 * rgb, 1.055 * rgb ** (1 / 2.4) - 0.055)
    return rgb.astype(np.float32)
