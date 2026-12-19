"""Episodes as arrays (shared by WP2-WP5).

An episode is one reality run of ``frames`` dreamed steps after reset:
an array (frames + 1, C, *spatial) whose frame 0 is the state the dream
starts from. Its identity is (reality, split, round, index); the seed
and the parameters follow from the protocol's seed namespaces, so two
splits cannot share an episode.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import protocol
from .reality import REALITIES

_NO_ROUNDS = ("selection", "test", "ceiling", "probe")


def episode_seed(split: str, index: int, round_: int = 0) -> int:
    base = protocol.constants()["seed_namespaces"][split]
    if not 0 <= index < 1_000_000 or not 0 <= round_ < 100:
        raise ValueError("index must be below 1e6 and round below 100")
    if split in _NO_ROUNDS and round_ != 0:
        raise ValueError(f"the {split} split has no rounds")
    return base + 1_000_000 * round_ + index


def generate(reality, split: str, n: int, frames: int, round_: int = 0) -> dict:
    """Run ``n`` episodes. Returns x (n, frames + 1, C, *spatial) float32,
    cond (n, P) in the sorted order of the parameter names, the seeds and
    the solver steps charged (burn-in included)."""
    stride = int(reality.config["frame_stride"])
    names = sorted(reality.param_ranges)
    before = reality.steps_spent
    xs, conds, seeds = [], [], []
    for i in range(n):
        seed = episode_seed(split, i, round_)
        p = reality.sample_params(np.random.default_rng(seed))
        s = reality.reset(p, seed)
        _, fr = reality.trajectory(s, frames, stride)
        xs.append(np.concatenate([np.asarray(s.u)[None], np.asarray(fr)]))
        conds.append([p[k] for k in names])
        seeds.append(seed)
    return {
        "x": np.stack(xs).astype(np.float32),
        "cond": np.asarray(conds, dtype=np.float32),
        "seeds": np.asarray(seeds, dtype=np.int64),
        "solver_steps": np.int64(reality.steps_spent - before),
        "param_names": np.asarray(names),
    }


def load_or_generate(reality_name: str, split: str, n: int, frames: int, round_: int = 0, cache_dir: Path | None = None) -> dict:
    """Cached under out/icwm2027/data/ (git-ignored). The cache key holds
    a hash of the reality's config and of the seed namespaces, so a
    changed grid, range or namespace never reuses old episodes."""
    from .records import repo_root, sha256_json

    reality = REALITIES[reality_name]()
    tag = sha256_json({"config": reality.config, "seeds": protocol.constants()["seed_namespaces"]})[:12]
    cache_dir = cache_dir or (repo_root() / "out" / "icwm2027" / "data")
    path = cache_dir / f"{reality_name}-{split}-r{round_}-n{n}-f{frames}-{tag}.npz"
    if path.is_file():
        return dict(np.load(path))
    d = generate(reality, split, n, frames, round_)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez(path, **d)
    return d
