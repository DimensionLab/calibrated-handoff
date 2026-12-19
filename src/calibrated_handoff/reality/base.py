"""The reality interface (WP1).

The solver is reality. The loop needs to draw parameters, reset to a
state on the attractor, step, restart from a state a model proposes, and
price a call. Every reality implements this protocol; the loop never
imports a concrete solver.

Arrays inside a reality are JAX arrays. They cross to torch by DLPack
(``to_torch`` / ``from_torch``), which shares memory on the CPU and does
not round-trip through Python floats, so a state that crosses and comes
back is bit-identical.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Protocol, runtime_checkable

import numpy as np


@dataclass(frozen=True)
class Params:
    """Physical parameters of one episode, as (name, value) pairs.

    A tuple of pairs rather than a dict so that it hashes: the stepper
    cache and the split hashes (WP5) key on it.
    """

    items: tuple[tuple[str, float], ...]

    @classmethod
    def of(cls, values: Mapping[str, float]) -> "Params":
        return cls(tuple(sorted((str(k), float(v)) for k, v in values.items())))

    def __getitem__(self, name: str) -> float:
        for k, v in self.items:
            if k == name:
                return v
        raise KeyError(name)

    def as_dict(self) -> dict[str, float]:
        return dict(self.items)


@dataclass(frozen=True)
class State:
    """A solver state: the field, the solver-step counter and the parameters.

    ``u`` has shape (channels, *spatial). ``step`` counts solver steps
    since the end of the burn-in of the episode.
    """

    u: Any
    step: int
    params: Params


@dataclass(frozen=True)
class Cost:
    """What a call costs: solver steps, wall seconds, and where it ran.

    ``wall_seconds`` is ``solver_steps`` times a per-step time that was
    measured on ``device`` (see ``cost.measure_step_seconds``); it is
    ``None`` until that measurement has been made. It is never estimated.
    """

    solver_steps: int
    wall_seconds: float | None
    device: str


@runtime_checkable
class Reality(Protocol):
    name: str

    def sample_params(self, rng: np.random.Generator) -> Params: ...

    def reset(self, p: Params, seed: int) -> State: ...

    def step(self, s: State, n: int) -> State: ...

    def restart(self, s_dreamed: State) -> State: ...

    def cost(self, n_steps: int) -> Cost: ...


def to_torch(u: Any):
    """JAX array -> torch tensor, zero-copy on the CPU (DLPack)."""
    import torch

    return torch.from_dlpack(u)


def from_torch(t: Any):
    """torch tensor -> JAX array (DLPack). Tensors on MPS or CUDA are
    copied to the CPU first: JAX here is a CPU build."""
    import jax.numpy as jnp

    t = t.detach()
    if t.device.type != "cpu":
        t = t.cpu()
    return jnp.from_dlpack(t.contiguous())


def rel_l2(a: Any, b: Any) -> np.ndarray:
    """Relative L2 discrepancy ||a - b|| / ||b|| over all but the first
    (time or batch) axis. ``b`` is the reference. This is the error e(t)
    of the protocol."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    d = (a - b).reshape(a.shape[0], -1)
    return np.linalg.norm(d, axis=1) / np.linalg.norm(b.reshape(b.shape[0], -1), axis=1)
