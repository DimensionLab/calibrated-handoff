"""WP1 acceptance tests for the Exponax realities.

Expected accuracies and where they come from are stated per test.
"""

import numpy as np
import pytest

from calibrated_handoff.reality import REALITIES, Params, Reality, State, from_torch, rel_l2, to_torch

# Short episodes keep the suite fast; the properties tested do not depend
# on the length of the burn-in.
FAST = {"ks": {"burn_in_steps": 400}, "kolmogorov": {"burn_in_steps": 300}}
N_HALF = {"ks": 200, "kolmogorov": 100}


def make(name):
    cls = REALITIES[name]
    cfg = dict(cls().config)
    cfg.update(FAST[name])
    return cls(cfg)


@pytest.fixture(scope="module", params=["ks", "kolmogorov"])
def reality(request):
    return make(request.param)


def test_implements_protocol(reality):
    """Contract: both realities implement the Reality protocol."""
    assert isinstance(reality, Reality)


def test_restart_exactness(reality):
    """restart(true_state) continues identically to the uninterrupted run.

    Expected: relative L2 difference below 1e-6 in float32 (the plan's
    WP1 tolerance). Source of the expectation: an ETDRK spectral stepper
    is a pure function of the field, so a state that leaves through
    DLPack to torch, comes back and is restarted must give the same
    floating-point trajectory; the tolerance leaves room only for a
    backend that reorders arithmetic. On the CPU the observed difference
    is exactly 0 (asserted separately below as the stronger statement,
    and reported by the test on failure).
    """
    n = N_HALF[reality.name]
    p = reality.sample_params(np.random.default_rng(0))
    s0 = reality.reset(p, seed=1)
    straight = reality.step(s0, 2 * n)

    mid = reality.step(s0, n)
    handed = to_torch(mid.u).clone()  # leaves JAX: what a world model would hold
    back = reality.restart(State(u=handed, step=mid.step, params=mid.params))
    resumed = reality.step(back, n)

    assert resumed.step == straight.step == 2 * n
    err = float(rel_l2(np.asarray(resumed.u)[None], np.asarray(straight.u)[None])[0])
    assert err < 1e-6, f"restart drifted: relative L2 {err:.3e}"
    assert np.array_equal(np.asarray(resumed.u), np.asarray(straight.u)), f"not bit-identical (rel L2 {err:.3e})"


def test_restart_matters(reality):
    """Falsification partner of the test above: the restart test can fail.

    A state perturbed by 1e-3 relative (far above float32 round-off)
    must NOT reproduce the uninterrupted run to 1e-6. If this passed
    with a perturbed state, restart exactness would be vacuous.
    """
    n = N_HALF[reality.name]
    p = reality.sample_params(np.random.default_rng(0))
    s0 = reality.reset(p, seed=1)
    straight = reality.step(s0, 2 * n)
    mid = reality.step(s0, n)
    u = np.asarray(mid.u)
    bad = u * (1.0 + 1e-3 * np.sign(u))
    resumed = reality.step(reality.restart(State(u=bad, step=mid.step, params=p)), n)
    err = float(rel_l2(np.asarray(resumed.u)[None], np.asarray(straight.u)[None])[0])
    assert err > 1e-6


def test_same_seed_same_trajectory(reality):
    """Same parameters and seed give the same trajectory, bit for bit,
    from two independently constructed realities; a different seed does
    not. Expected: exact equality (deterministic XLA CPU kernels, no
    stochastic term in either equation)."""
    other = make(reality.name)
    p = reality.sample_params(np.random.default_rng(3))
    assert p == other.sample_params(np.random.default_rng(3))
    _, a = reality.trajectory(reality.reset(p, 7), 8, 5)
    _, b = other.trajectory(other.reset(p, 7), 8, 5)
    _, c = other.trajectory(other.reset(p, 8), 8, 5)
    assert np.array_equal(np.asarray(a), np.asarray(b))
    assert not np.array_equal(np.asarray(a), np.asarray(c))


def test_trajectory_agrees_with_step(reality):
    """trajectory(n, every) and repeated step(every) are the same run."""
    p = reality.sample_params(np.random.default_rng(4))
    s = reality.reset(p, 2)
    end, frames = reality.trajectory(s, 3, 10)
    t = s
    for k in range(3):
        t = reality.step(t, 10)
        assert np.array_equal(np.asarray(frames[k]), np.asarray(t.u))
    assert end.step == t.step == 30


def test_params_inside_ranges(reality):
    """Exact: sampled parameters lie inside the protocol ranges."""
    rng = np.random.default_rng(5)
    for _ in range(50):
        p = reality.sample_params(rng)
        for k, v in p.items:
            lo, hi = reality.param_ranges[k]
            assert lo <= v <= hi


def test_restart_rejects_bad_fields(reality):
    """Contract: restart refuses wrong shapes and non-finite fields."""
    p = reality.sample_params(np.random.default_rng(0))
    good = np.zeros(reality.shape, dtype=np.float32)
    with pytest.raises(ValueError):
        reality.restart(State(u=good[..., :-1], step=0, params=p))
    bad = good.copy()
    bad.flat[0] = np.nan
    with pytest.raises(ValueError):
        reality.restart(State(u=bad, step=0, params=p))


def test_ledger_and_cost(reality):
    """Every solver step is charged, burn-in included; wall time is None
    until it has been measured on this machine and is then steps times
    the measured per-step time."""
    r = make(reality.name)
    p = r.sample_params(np.random.default_rng(0))
    s = r.reset(p, 0)
    assert r.steps_spent == r.burn_in_steps
    r.step(s, 12)
    r.trajectory(s, 2, 5)
    assert r.steps_spent == r.burn_in_steps + 22
    assert r.cost(100).solver_steps == 100 and r.cost(100).wall_seconds is None
    m = r.measure_cost(p, n_steps=50, repeats=2)
    c = r.cost(100)
    assert c.wall_seconds == pytest.approx(100 * m["seconds_per_step_median"]) and c.wall_seconds > 0
    assert r.steps_spent == r.burn_in_steps + 22  # the benchmark is not an episode


def test_dlpack_round_trip_is_exact(reality):
    """Exact (bit-identical): a state through DLPack and back is unchanged."""
    p = reality.sample_params(np.random.default_rng(0))
    s = reality.reset(p, 3)
    t = to_torch(s.u)
    assert tuple(t.shape) == reality.shape and str(t.dtype) == "torch.float32"
    assert np.array_equal(np.asarray(from_torch(t)), np.asarray(s.u))


def test_twins_separate():
    """The KS twin discrepancy starts at the protocol perturbation and
    grows: chaos, the reason a ceiling exists. Expected: initial relative
    discrepancy within a factor 2 of twin_perturbation (white noise of
    that relative std; the factor allows for the finite sample of 256
    points and the field's nonzero mean), and at least 100 times larger
    after 150 time units (growth rates between 0.05 and 0.16 per time
    unit were observed in the exploratory runs of 11 Nov 2026, which
    give factors above e^7; 100 is a loose lower bound)."""
    r = REALITIES["ks"]()
    p = Params.of({"hyperviscosity": 1.0})
    s = r.reset(p, 0)
    t = r.twin(s, 0)
    e0 = float(rel_l2(np.asarray(t.u)[None], np.asarray(s.u)[None])[0])
    assert 0.5 * r.twin_perturbation < e0 < 2.0 * r.twin_perturbation
    a, b = r.step(s, 600), r.step(t, 600)
    e1 = float(rel_l2(np.asarray(b.u)[None], np.asarray(a.u)[None])[0])
    assert e1 > 100 * e0


def test_shared_program_is_exact(reality):
    """All parameter sets share one compiled program (ExponaxReality.
    stepper). Expected: bit-identical to a stepper built directly by
    Exponax for that parameter set, for parameters at both ends of every
    range; it would differ if Exponax read a parameter float at call
    time instead of baking it into its arrays."""
    from calibrated_handoff.reality._exponax import _roll

    r = make(reality.name)
    lo = Params.of({k: v[0] for k, v in r.param_ranges.items()})
    hi = Params.of({k: v[1] for k, v in r.param_ranges.items()})
    u0 = r.initial_condition(0)
    for p in (lo, hi, lo):  # lo first fixes the shared static part
        shared = _roll(r.stepper(p), u0, 60)
        direct = _roll(r._make_stepper(p), u0, 60)
        assert np.array_equal(np.asarray(shared), np.asarray(direct))
    assert not np.array_equal(np.asarray(_roll(r.stepper(lo), u0, 60)), np.asarray(_roll(r.stepper(hi), u0, 60)))
