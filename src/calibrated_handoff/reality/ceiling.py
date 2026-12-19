"""Twin predictability ceiling (WP1 acceptance test 3).

Two solver runs from states that differ by the protocol's twin
perturbation separate at the rate chaos sets. The time at which their
relative L2 discrepancy first exceeds epsilon is a ceiling on the useful
horizon of *any* model that knows the state only to that precision: no
world model can be asked to dream further than the solver's own twin
stays within tolerance. It is measured, and written into the protocol,
before any model trains, so that a later horizon is read against it
rather than chosen after the fact.

    python -m calibrated_handoff.reality.ceiling --reality ks --episodes 64
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from .. import records
from . import REALITIES
from .base import rel_l2
from .cost import device_name

# Seed namespace of the ceiling episodes (PROTOCOL.md, "Seeds"): disjoint
# from the train, calibration, selection and test namespaces.
CEILING_SEED_BASE = 500_000_000


def measure(reality_name: str, episodes: int) -> dict:
    reality = REALITIES[reality_name]()
    cfg = reality.config
    step_time = reality.measure_cost()  # warm, median of 5; not charged to the ledger
    stride, frames, eps = int(cfg["frame_stride"]), int(cfg["ceiling_frames"]), float(cfg["epsilon"])
    rng = np.random.default_rng(CEILING_SEED_BASE)
    err = np.empty((episodes, frames))
    for i in range(episodes):
        p = reality.sample_params(rng)
        s = reality.reset(p, CEILING_SEED_BASE + i)
        t = reality.twin(s, CEILING_SEED_BASE + i)
        _, a = reality.trajectory(s, frames, stride)
        _, b = reality.trajectory(t, frames, stride)
        err[i] = rel_l2(np.asarray(b), np.asarray(a))
    crossed = err > eps
    # First dreamed step (1-based) at which the twin is outside epsilon;
    # frames + 1 marks an episode that never crossed inside the run.
    first = np.where(crossed.any(axis=1), crossed.argmax(axis=1) + 1, frames + 1)
    q = lambda x, p: float(np.quantile(x, p))  # noqa: E731
    return {
        "episodes": int(episodes),
        "frames": frames,
        "frame_stride": stride,
        "time_per_frame": stride * reality.dt,
        "epsilon": eps,
        "twin_perturbation": reality.twin_perturbation,
        "never_crossed": int((first > frames).sum()),
        "first_crossing_frame": {
            "min": int(first.min()),
            "q10": q(first, 0.10),
            "median": q(first, 0.50),
            "q90": q(first, 0.90),
            "max": int(first.max()),
        },
        "error_quantiles_by_frame": {
            "frame": list(range(1, frames + 1)),
            "q10": np.quantile(err, 0.10, axis=0).tolist(),
            "median": np.quantile(err, 0.50, axis=0).tolist(),
            "q90": np.quantile(err, 0.90, axis=0).tolist(),
        },
        "seconds_per_solver_step": step_time,
        "solver_steps": int(reality.steps_spent),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--reality", choices=sorted(REALITIES), required=True)
    ap.add_argument("--episodes", type=int, default=64)
    a = ap.parse_args(argv)
    reality_cfg = REALITIES[a.reality]().config
    rec = records.new_record("ceiling", a.reality, None, CEILING_SEED_BASE, {"reality": reality_cfg, "episodes": a.episodes}, device_name())
    m = measure(a.reality, a.episodes)
    rec["solver_steps"] = m.pop("solver_steps")
    rec["metrics"] = m
    path = records.write_record(records.finish(rec))
    f = m["first_crossing_frame"]
    print(json.dumps({"record": str(path), "reality": a.reality, "episodes": a.episodes, "epsilon": m["epsilon"], "time_per_frame": m["time_per_frame"], "first_crossing_frame": f, "never_crossed": m["never_crossed"], "seconds_per_solver_step": m["seconds_per_solver_step"], "solver_steps": rec["solver_steps"], "protocol_sha256": rec["protocol_sha256"], "commit": rec["commit"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
