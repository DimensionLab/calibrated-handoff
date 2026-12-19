"""Shared implementation of the Exponax realities.

Exponax (MIT, Felix Koehler)
integrates semi-linear PDEs on periodic domains with a Fourier
pseudo-spectral discretisation and exponential time differencing
Runge-Kutta. The state of such a solver is the field itself: there is no
hidden history, so a restart is exact if and only if the field handed
back is the field that was handed out. ``restart`` therefore validates
and casts but does not project, filter or re-normalise; any such
operation would perturb a true state at round-off and chaos would
amplify the perturbation (see tests/test_reality.py).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import yaml

from .base import Cost, Params, State
from .cost import device_name, measure_step_seconds


def _advance(stepper, u, n):
    return jax.lax.scan(lambda c, _: (stepper(c), None), u, None, length=n)[0]


@eqx.filter_jit
def _roll(stepper, u, n: int):
    """n solver steps, returning the final field."""
    return _advance(stepper, u, n)


@eqx.filter_jit
def _trajectory(stepper, u, n_frames: int, every: int):
    """n_frames frames, ``every`` solver steps apart; frame 0 is the field
    after the first ``every`` steps."""

    def body(c, _):
        c = _advance(stepper, c, every)
        return c, c

    return jax.lax.scan(body, u, None, length=n_frames)[1]


class ExponaxReality:
    """A periodic spectral reality with uniformly sampled parameters.

    Subclasses set ``name``, ``num_spatial_dims`` and ``_make_stepper``.
    Config keys (see configs/realities/*.yaml): ``domain_extent``,
    ``num_points``, ``dt``, ``param_ranges`` {name: [lo, hi]},
    ``ic_cutoff``, ``burn_in_steps``, ``twin_perturbation``.
    """

    name = "exponax"
    num_spatial_dims = 1

    def __init__(self, config: dict | str | Path):
        if not isinstance(config, dict):
            config = yaml.safe_load(Path(config).read_text())
        self.config = config
        self.domain_extent = float(config["domain_extent"])
        self.num_points = int(config["num_points"])
        self.dt = float(config["dt"])
        self.param_ranges = {k: (float(v[0]), float(v[1])) for k, v in config["param_ranges"].items()}
        self.ic_cutoff = int(config["ic_cutoff"])
        self.burn_in_steps = int(config["burn_in_steps"])
        self.twin_perturbation = float(config["twin_perturbation"])
        self._steppers: dict[Params, Any] = {}
        self._static_ref = None
        self._step_seconds: dict | None = None
        # Ledger of solver steps this object has run, burn-in included.
        # The cost model charges every solver step to whoever asked.
        self.steps_spent = 0

    # -- to be provided by the subclass ---------------------------------
    def _make_stepper(self, p: Params):
        raise NotImplementedError

    # -- protocol --------------------------------------------------------
    @property
    def shape(self) -> tuple[int, ...]:
        return (1,) + (self.num_points,) * self.num_spatial_dims

    def stepper(self, p: Params):
        """The stepper for ``p``, built so that all parameter sets share
        one compiled program.

        An Exponax stepper is a pytree: arrays (the ETDRK coefficients,
        the forcing) and static Python values (sizes, and the parameter
        floats it was built from). ``filter_jit`` recompiles whenever a
        static value changes, i.e. for every new episode (about 1.7 s
        each on an M1 Max in the first ceiling run). The floats are only
        read while the arrays are built, so the arrays of this ``p`` are
        combined with the static part of the first stepper made. That
        the result steps bit-identically to a directly built stepper is
        asserted in tests/test_reality.py::test_shared_program_is_exact.
        """
        if p not in self._steppers:
            dynamic, static = eqx.partition(self._make_stepper(p), eqx.is_array)
            if self._static_ref is None:
                self._static_ref = static
            self._steppers[p] = eqx.combine(dynamic, self._static_ref)
        return self._steppers[p]

    def sample_params(self, rng: np.random.Generator) -> Params:
        # Sorted names: the draw order must not depend on dict order.
        return Params.of({k: rng.uniform(*self.param_ranges[k]) for k in sorted(self.param_ranges)})

    def initial_condition(self, seed: int):
        import exponax as ex

        gen = ex.ic.RandomTruncatedFourierSeries(self.num_spatial_dims, cutoff=self.ic_cutoff)
        return gen(self.num_points, key=jax.random.PRNGKey(int(seed)))

    def reset(self, p: Params, seed: int) -> State:
        """A state on the attractor: a random smooth field, burnt in."""
        u = _roll(self.stepper(p), self.initial_condition(seed), self.burn_in_steps)
        self.steps_spent += self.burn_in_steps
        return State(u=u, step=0, params=p)

    def step(self, s: State, n: int) -> State:
        if n < 0:
            raise ValueError("n must be non-negative")
        if n == 0:
            return s
        u = _roll(self.stepper(s.params), s.u, int(n))
        self.steps_spent += int(n)
        return State(u=u, step=s.step + int(n), params=s.params)

    def trajectory(self, s: State, n_frames: int, every: int = 1) -> tuple[State, Any]:
        """Step ``n_frames * every`` solver steps and keep a frame every
        ``every`` steps. Returns the final state and the frames
        (n_frames, channels, *spatial)."""
        frames = _trajectory(self.stepper(s.params), s.u, int(n_frames), int(every))
        n = int(n_frames) * int(every)
        self.steps_spent += n
        return State(u=frames[-1], step=s.step + n, params=s.params), frames

    def restart(self, s_dreamed: State) -> State:
        """Turn a proposed field into a solver state.

        Accepts a JAX array, a numpy array or a torch tensor in
        ``s_dreamed.u``. Checks shape and finiteness and casts to the
        solver dtype. No projection (module docstring): a true state
        comes back bit-identical, which is what makes the restart exact.
        """
        u = s_dreamed.u
        if type(u).__module__.startswith("torch"):
            from .base import from_torch

            u = from_torch(u)
        u = jnp.asarray(u, dtype=jnp.float32)
        if u.shape != self.shape:
            raise ValueError(f"restart: field has shape {u.shape}, the solver needs {self.shape}")
        if not bool(jnp.isfinite(u).all()):
            raise ValueError("restart: field has non-finite values; the solver cannot start from it")
        return State(u=u, step=int(s_dreamed.step), params=s_dreamed.params)

    def twin(self, s: State, seed: int) -> State:
        """The same state with a small perturbation: white noise of
        standard deviation ``twin_perturbation`` times the field's own.
        Two twins bound how long any dream can be right when the state is
        only known to that precision."""
        noise = jax.random.normal(jax.random.PRNGKey(int(seed)), s.u.shape, dtype=s.u.dtype)
        return State(u=s.u + self.twin_perturbation * jnp.std(s.u) * noise, step=s.step, params=s.params)

    def measure_cost(self, p: Params | None = None, n_steps: int = 2000, repeats: int = 5) -> dict:
        """Measure seconds per solver step on this machine (warm, median
        of ``repeats``). The steps are not charged to the ledger: they
        are a benchmark, not an episode."""
        if p is None:
            p = Params.of({k: 0.5 * (lo + hi) for k, (lo, hi) in self.param_ranges.items()})
        stepper = self.stepper(p)
        u0 = _roll(stepper, self.initial_condition(0), self.burn_in_steps)

        def run(n: int) -> None:
            _roll(stepper, u0, n).block_until_ready()

        self._step_seconds = measure_step_seconds(run, n_steps=n_steps, repeats=repeats)
        return self._step_seconds

    def cost(self, n_steps: int) -> Cost:
        wall = None
        if self._step_seconds is not None:
            wall = n_steps * self._step_seconds["seconds_per_step_median"]
        return Cost(solver_steps=int(n_steps), wall_seconds=wall, device=device_name())


def load_config(name: str) -> dict:
    """Read configs/realities/<name>.yaml from the package checkout."""
    from ..protocol import package_root

    return yaml.safe_load((package_root() / "configs" / "realities" / f"{name}.yaml").read_text())


RealityFactory = Callable[[], ExponaxReality]
