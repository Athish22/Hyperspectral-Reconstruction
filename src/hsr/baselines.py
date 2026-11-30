"""Classical per-pixel baselines: linear and root-polynomial regression (Lin & Finlayson, 2017).

These are trained in seconds and are surprisingly strong; any deep model should beat them.
Root-polynomial features are exposure-invariant (degree-1 homogeneous), which suits RGB->HS.
"""
from __future__ import annotations

import numpy as np


def root_poly_features(rgb: np.ndarray, degree: int = 2) -> np.ndarray:
    r, g, b = (rgb[..., i] for i in range(3))
    feats = [r, g, b]
    if degree >= 2:
        feats += [np.sqrt(r * g), np.sqrt(g * b), np.sqrt(r * b)]
    if degree >= 3:
        feats += [np.cbrt(r * g * g), np.cbrt(r * b * b), np.cbrt(g * r * r),
                  np.cbrt(g * b * b), np.cbrt(b * r * r), np.cbrt(b * g * g), np.cbrt(r * g * b)]
    return np.stack(feats, axis=-1)


class RegressionRecovery:
    def __init__(self, degree: int = 1, ridge: float = 1e-3):
        self.degree, self.ridge, self.W = degree, ridge, None

    def _feats(self, rgb):
        return rgb if self.degree == 1 else root_poly_features(rgb, self.degree)

    def fit(self, rgbs: list[np.ndarray], cubes: list[np.ndarray], n_per_image: int = 20000, seed: int = 0):
        rng = np.random.default_rng(seed)
        X, Y = [], []
        for rgb, cube in zip(rgbs, cubes):
            f = self._feats(rgb).reshape(-1, self._feats(rgb[:1, :1]).shape[-1])
            idx = rng.choice(len(f), size=min(n_per_image, len(f)), replace=False)
            X.append(f[idx]), Y.append(cube.reshape(-1, cube.shape[-1])[idx])
        X, Y = np.concatenate(X).astype(np.float64), np.concatenate(Y).astype(np.float64)
        A = X.T @ X + self.ridge * len(X) * np.eye(X.shape[1]) / 1e3
        self.W = np.linalg.solve(A, X.T @ Y)
        return self

    def predict(self, rgb: np.ndarray) -> np.ndarray:
        return np.clip(self._feats(rgb) @ self.W, 0, None).astype(np.float32)
