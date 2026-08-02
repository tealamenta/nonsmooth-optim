"""Nonsmooth test problems.

Least absolute deviations (LAD) regression:
    f(w) = (1/n) * || X (w - w_star) ||_1
Minimum value 0 attained at w = w_star; f is polyhedral, nonsmooth exactly at
the optimum (and on a union of hyperplanes). Columns of X are badly scaled to
make adaptive (per-coordinate) methods shine.
"""

from __future__ import annotations

import numpy as np


class LADRegression:
    """f(w) = mean(|X(w - w*)|); subgradient = X^T sign(X(w - w*)) / n."""

    def __init__(self, n: int = 200, d: int = 20, cond_decades: float = 4.0, seed: int = 0):
        rng = np.random.default_rng(seed)
        X = rng.standard_normal((n, d))
        # per-column scaling spanning `cond_decades` orders of magnitude
        scales = np.logspace(-cond_decades / 2, cond_decades / 2, d)
        self.X = X * scales[None, :]
        self.w_star = rng.standard_normal(d)
        self.n, self.d = n, d

    def f(self, w: np.ndarray) -> float:
        return float(np.abs(self.X @ (w - self.w_star)).mean())

    def subgrad(self, w: np.ndarray) -> np.ndarray:
        r = self.X @ (w - self.w_star)
        return self.X.T @ np.sign(r) / self.n

    def w0(self, seed: int = 1) -> np.ndarray:
        rng = np.random.default_rng(seed)
        return self.w_star + rng.standard_normal(self.d)
