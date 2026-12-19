"""Synthetic exchangeable episodes for the CRC tests.

Not a model of any solver. The error grows exponentially at a random
rate with a slow oscillation on top (so that it is not monotone in time,
as real rollout errors are not), and the score is the log-error seen
through noise: an informative but imperfect monitor.
"""

import numpy as np

H = 64
EPS = 0.1
# Solver-only action first, then thresholds across the score range.
LAMS = np.concatenate([[-np.inf], np.linspace(-12.0, 4.0, 201)])


def episodes(rng: np.random.Generator, n: int, rate_scale: float = 1.0, noise: float = 0.7):
    t = np.arange(1, H + 1)
    rate = rate_scale * rng.lognormal(mean=np.log(0.12), sigma=0.5, size=(n, 1))
    phase = rng.uniform(0, 2 * np.pi, size=(n, 1))
    log_e = np.log(1e-4) + rate * t + 0.8 * np.sin(0.45 * t + phase)
    S = log_e + noise * rng.standard_normal((n, H))
    return S, np.exp(log_e)
