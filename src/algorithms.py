"""First-order methods for nonsmooth problems (NumPy, deterministic full subgradient).

All methods share the signature run(problem, w0, n_iters, **params) and return
the history of best-so-far objective values f_best_k (standard for subgradient
methods, whose last iterate need not be monotone).
"""

from __future__ import annotations

import numpy as np


def subgradient_constant(problem, w0, n_iters: int, step: float = 0.1):
    w = w0.copy()
    best, hist = np.inf, []
    for _ in range(n_iters):
        best = min(best, problem.f(w))
        hist.append(best)
        w -= step * problem.subgrad(w)
    return np.array(hist)


def subgradient_diminishing(problem, w0, n_iters: int, c: float = 1.0):
    """Polyak-style diminishing steps c / sqrt(k+1): the classical O(1/sqrt(k)) scheme."""
    w = w0.copy()
    best, hist = np.inf, []
    for k in range(n_iters):
        best = min(best, problem.f(w))
        hist.append(best)
        w -= c / np.sqrt(k + 1) * problem.subgrad(w)
    return np.array(hist)


def adagrad(problem, w0, n_iters: int, step: float = 1.0, eps: float = 1e-12):
    """Diagonal AdaGrad (Duchi et al., 2011) with subgradients."""
    w = w0.copy()
    G = np.zeros_like(w)
    best, hist = np.inf, []
    for _ in range(n_iters):
        best = min(best, problem.f(w))
        hist.append(best)
        g = problem.subgrad(w)
        G += g * g
        w -= step * g / (np.sqrt(G) + eps)
    return np.array(hist)


def adam(problem, w0, n_iters: int, step: float = 0.05,
         b1: float = 0.9, b2: float = 0.999, eps: float = 1e-8):
    w = w0.copy()
    m = np.zeros_like(w)
    v = np.zeros_like(w)
    best, hist = np.inf, []
    for k in range(1, n_iters + 1):
        best = min(best, problem.f(w))
        hist.append(best)
        g = problem.subgrad(w)
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        mh = m / (1 - b1 ** k)
        vh = v / (1 - b2 ** k)
        w -= step * mh / (np.sqrt(vh) + eps)
    return np.array(hist)
