"""Bootstrap confidence intervals for per-sample benchmark scores."""

from __future__ import annotations

import numpy as np


def bootstrap_ci(scores, n_boot: int = 10_000, alpha: float = 0.05, seed: int = 0):
    """Mean and percentile CI of the mean. Scores are per-sample, on the reported scale."""
    x = np.asarray(scores, dtype=float)
    if x.ndim != 1 or x.size == 0:
        raise ValueError("scores must be a non-empty 1-D sequence")
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, x.size, size=(n_boot, x.size))].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(x.mean()), float(lo), float(hi)


def paired_diff_ci(a, b, n_boot: int = 10_000, alpha: float = 0.05, seed: int = 0):
    """CI of mean(a - b) when a[i] and b[i] are scores on the same sample i."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("paired scores must have the same length")
    return bootstrap_ci(a - b, n_boot=n_boot, alpha=alpha, seed=seed)
