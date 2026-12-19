"""KS acquisition policies for the equal-budget comparison (protocol §7.3).

Policies return candidate indices and their handoff times in dream frames.
A zero handoff always means that the solver uses the true start.
"""

from __future__ import annotations

import numpy as np

from . import crc, monitors as M


def random(count: int) -> tuple[np.ndarray, np.ndarray]:
    """The starts are already random draws from the train namespace."""
    return np.arange(count), np.zeros(count, dtype=int)


def grounded(dreams: list[M.Dream], scale, calibration: crc.CRCResult) -> tuple[np.ndarray, np.ndarray]:
    """Stop the first candidates at the calibrated M1 rule, including tau=0."""
    ids, tau = random(len(dreams))
    if calibration.index != 0:
        m1 = M.EnsembleSpread()
        for i, d in enumerate(dreams):
            scores = scale.combine({m1.name: m1.score(d)})
            tau[i] = crc.stopping_time(scores, calibration.lam_hat)
    return ids, tau


def uniform_time(count: int, frames: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """The same first starts, with integer times uniform on [0, frames]."""
    return np.arange(count), rng.integers(0, frames + 1, size=count)


def al_ensemble_variance(fields: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray]:
    """Rank decoded (member, time, candidate, channel, spatial...) dreams.

    Average the pointwise population variance over time and the whole
    field; break ties by candidate order.
    """
    variance = fields.var(axis=0, dtype=np.float64)
    score = variance.mean(axis=(0, *range(2, variance.ndim)))
    return np.argsort(-score, kind="stable")[:count], np.zeros(count, dtype=int)


def difficulty_probabilities(candidate_nu, pool_nu, pool_error, nu_range) -> np.ndarray:
    """Per-candidate probability proportional to the pair-mean error in its bin."""
    edges = np.linspace(*nu_range, 6)[1:-1]  # 5 equal bins, including the endpoints
    bins = np.searchsorted(edges, pool_nu, side="right")
    candidates = np.searchsorted(edges, candidate_nu, side="right")
    counts = np.bincount(bins, minlength=5)
    if np.any(counts[candidates] == 0):
        raise ValueError("difficulty_biased: a candidate bin has no training pairs; its weight is undefined")
    sums = np.bincount(bins, weights=pool_error, minlength=5)
    weights = sums[candidates] / counts[candidates]
    if not np.isfinite(weights).all() or weights.sum() <= 0:
        raise ValueError("difficulty_biased: candidate weights cannot be normalised")
    return weights / weights.sum()


def difficulty_biased(candidate_nu, pool_nu, pool_error, nu_range, count: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Sample starts without replacement using the bin difficulty weights."""
    prob = difficulty_probabilities(candidate_nu, pool_nu, pool_error, nu_range)
    if np.count_nonzero(prob) < count:
        raise ValueError("difficulty_biased: too few candidates have positive weight")
    return rng.choice(len(prob), size=count, replace=False, p=prob), np.zeros(count, dtype=int)
