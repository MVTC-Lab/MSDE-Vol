"""Bounded paired date-block inference; operates on daily saved loss contrasts."""

import numpy as np


def block_bootstrap(differences, block_length, *, repetitions=9999, seed=20261122, batch_size=200):
    """Return pointwise percentile CIs and two-sided centered-bootstrap p-values.

    All columns use the same sampled date blocks. Columns are paired loss
    differences (reference minus proposed); positive values favor the proposal.
    """
    d = np.asarray(differences, dtype=np.float64)
    if d.ndim != 2 or not np.isfinite(d).all() or len(d) < 6:
        raise ValueError("Finite time-by-comparison contrasts are required")
    n = len(d)
    if not isinstance(block_length, (int, np.integer)) or not 1 <= block_length <= n:
        raise ValueError("Legal fixed date-block length required")
    rng = np.random.default_rng(seed)
    means = d.mean(axis=0)
    draws = np.empty((repetitions, d.shape[1]), dtype=np.float64)
    blocks = (n + block_length - 1) // block_length
    offsets = np.arange(block_length)
    for start in range(0, repetitions, batch_size):
        stop = min(start + batch_size, repetitions)
        starts = rng.integers(0, n, size=(stop - start, blocks))
        indices = ((starts[:, :, None] + offsets) % n).reshape(stop - start, -1)[:, :n]
        draws[start:stop] = d[indices].mean(axis=1)
    lower, upper = np.quantile(draws, [0.025, 0.975], axis=0)
    centered = draws - means
    threshold = np.maximum(0.0, np.abs(means) - 1e-14)
    p = (1 + (np.abs(centered) >= threshold).sum(axis=0)) / (repetitions + 1)
    return dict(mean_difference=means, ci_lower=lower, ci_upper=upper, p_value=p, bootstrap_means=draws)


def holm(p_values):
    p = np.asarray(p_values, dtype=np.float64)
    if p.ndim != 1 or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Finite p-values between zero and one required")
    order = np.argsort(p, kind="stable")
    adjusted = np.minimum(1.0, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    result = np.empty_like(adjusted)
    result[order] = adjusted
    return result


def main_block_length(n, horizon):
    # A prespecified date-persistence heuristic, not a claim of exact h-dependence.
    return min(n, max(horizon, int(np.ceil(1.5 * n ** (1 / 3)))))
