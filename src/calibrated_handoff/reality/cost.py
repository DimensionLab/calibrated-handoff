"""Pricing a reality call (WP1).

The unit that budgets are written in is the solver step: it does not
depend on the machine. Wall time is recorded beside it so that the
economics (WP8) can be stated, and it is always a measurement on a named
device, never a figure carried over from another machine.
"""

from __future__ import annotations

import platform
import time
from typing import Callable

import numpy as np


def device_name() -> str:
    """The device JAX runs on, with the host CPU, e.g. 'jax:cpu:0 (arm; Darwin)'."""
    import jax

    d = jax.devices()[0]
    return f"jax:{d.platform}:{d.id} ({platform.machine()}; {platform.system()})"


def measure_step_seconds(run: Callable[[int], None], n_steps: int = 2000, repeats: int = 5) -> dict:
    """Time ``run(n_steps)`` ``repeats`` times after one warm-up call.

    ``run`` must block until the result is ready. The warm-up call pays
    for JIT compilation and is not counted (the repo's warm-up rule for
    throughput numbers). Returns the median and the spread so that a
    caller can report an interval rather than one number.
    """
    run(n_steps)
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        run(n_steps)
        samples.append((time.perf_counter() - t0) / n_steps)
    a = np.asarray(samples)
    return {
        "seconds_per_step_median": float(np.median(a)),
        "seconds_per_step_min": float(a.min()),
        "seconds_per_step_max": float(a.max()),
        "n_steps": int(n_steps),
        "repeats": int(repeats),
        "device": device_name(),
    }
