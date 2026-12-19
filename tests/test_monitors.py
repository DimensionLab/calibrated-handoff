"""WP3 tests: the import lint of the plan, and each monitor against a
case with a known answer. The AUROC of the plan's acceptance test is a
measurement on the selection split and is produced by
``python -m calibrated_handoff.monitors_eval``, not asserted here.
"""

import ast
from pathlib import Path

import numpy as np
import pytest

from calibrated_handoff import monitors as M

SRC = Path(M.__file__)


def test_monitors_do_not_import_reality():
    """Import lint (plan WP3): monitors.py may not import the reality
    package, directly or through another module of this package. A
    monitor that could reach the solver could read the future. Expected:
    the only imports are the standard library, numpy and scipy."""
    allowed = {"__future__", "dataclasses", "numpy", "scipy", "scipy.stats"}
    tree = ast.parse(SRC.read_text())
    seen = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            seen |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "relative import in monitors.py"
            seen.add(node.module)
    assert seen <= allowed, f"monitors.py imports {sorted(seen - allowed)}"


def dream(fields, start, **kw):
    return M.Dream(fields=fields, start=start, params=kw.pop("params", {"hyperviscosity": 1.0}), dt=kw.pop("dt", 1.0), domain_extent=kw.pop("L", 100.0), **kw)


def test_ensemble_spread_by_hand():
    """Two members at +a and -a around a mean field m: the RMS deviation
    is ||a|| and the score ||a|| / ||m|| (exact)."""
    m = np.ones((1, 8))
    a = 0.1 * np.ones((1, 8))
    f = np.stack([m + a, m - a])[:, None].repeat(3, axis=1)  # (2, 3, 1, 8)
    s = M.EnsembleSpread().score(dream(f, m))
    assert np.allclose(s, 0.1)
    with pytest.raises(ValueError):
        M.EnsembleSpread().score(dream(f[:1], m))


def test_ks_budget_closes_on_the_solver_and_not_with_wrong_viscosity():
    """The energy balance dE/dt = <u_x^2> - nu <u_xx^2> closes on true KS
    data. Expected: with frames one solver step apart (dt = 0.25) the
    trapezoid residual is below 10 % of the largest energy change per
    step. Source: an exploratory run on 11 Nov 2026 gave 5.5 % (nu =
    0.75) and 1.9 % (nu = 1.25); the remainder is the trapezoid rule and
    the solver's own second-order time error. Falsification: the same
    data judged with nu wrong by 20 % must give a residual at least 3
    times larger, or the monitor could not see a broken budget."""
    from calibrated_handoff.reality import ExponaxKS, Params  # the test may; the module may not

    r = ExponaxKS()
    nu = 0.75
    s = r.reset(Params.of({"hyperviscosity": nu}), 3)
    _, fr = r.trajectory(s, 64, 1)
    traj = np.concatenate([np.asarray(s.u)[None], np.asarray(fr)])[:, 0].astype(np.float64)

    def residual(nu_assumed):
        E, P = M.ks_energy_and_power(traj, nu_assumed, r.domain_extent)
        return np.abs(E[1:] - E[:-1] - r.dt * 0.5 * (P[1:] + P[:-1])).max(), np.abs(np.diff(E)).max()

    good, change = residual(nu)
    bad, _ = residual(1.2 * nu)
    print(f"budget residual / max energy change: {good / change:.4f}; wrong viscosity: {bad / change:.4f}")
    assert good < 0.10 * change
    assert bad > 3 * good

    # the monitor on a 'dream' that is the truth itself agrees with the direct computation
    d = M.Dream(fields=traj[None, 1:, None], start=traj[0][None], params={"hyperviscosity": nu}, dt=r.dt, domain_extent=r.domain_extent)
    E, _ = M.ks_energy_and_power(traj, nu, r.domain_extent)
    assert np.isclose(M.BudgetResidual().score(d).max(), good / E[0])


def test_energy_is_parseval():
    """E = (1/2) mean(u^2), computed spectrally (exact to round-off), for
    even and odd grid sizes."""
    rng = np.random.default_rng(0)
    for n in (64, 63):
        u = rng.standard_normal((3, n))
        E, _ = M.ks_energy_and_power(u, 1.0, 10.0)
        assert np.allclose(E, 0.5 * (u**2).mean(axis=-1), rtol=1e-12)


@pytest.mark.parametrize("ndim", [1, 2])
def test_spectrum_drift(ndim):
    """Zero for a dream that keeps the start spectrum (a translation),
    and log10(4) = 0.602 for a dream scaled by 2 (power x 4 in every
    shell; exact)."""
    rng = np.random.default_rng(1)
    start = rng.standard_normal((1,) + (32,) * ndim)
    shifted = np.roll(start, 5, axis=-1)
    f = np.stack([shifted, 2 * start])[None]  # (1, 2, 1, *spatial)
    s = M.SpectrumDrift().score(dream(f, start))
    assert s[0] < 1e-9
    assert np.isclose(s[1], np.log10(4.0), atol=1e-9)


def test_latent_mahalanobis():
    """Distance of the training mean is 0; a point k standard deviations
    out along one axis of an axis-aligned Gaussian scores k (expected
    within 5 %: the covariance is estimated from 20 000 samples)."""
    rng = np.random.default_rng(2)
    sd = np.array([1.0, 2.0, 0.5])
    mah = M.LatentMahalanobis().fit(rng.standard_normal((20000, 3)) * sd)
    z = np.zeros((1, 2, 3, 4))  # (M, T, C, spatial)
    z[0, 1, 1, :] = 3 * sd[1]
    s = mah.score(dream(np.zeros((1, 2, 1, 8)), np.zeros((1, 8)), latents=z))
    assert s[0] < 0.05 and abs(s[1] - 3.0) < 0.15


def test_stride_consistency():
    """Equal dreams score 0; a coarse dream off by 10 % scores 0.1 at
    the steps it covers."""
    f = np.ones((1, 4, 1, 8))
    sc = M.StrideConsistency()
    assert np.allclose(sc.score(dream(f, f[0, 0]), coarse=np.ones((2, 1, 8))), 0)
    assert np.allclose(sc.score(dream(f, f[0, 0]), coarse=1.1 * np.ones((2, 1, 8)))[1:], 0.1)
    with pytest.raises(ValueError):
        sc.score(dream(f, f[0, 0]))


def test_combiner_uses_training_statistics_only():
    """Exact: standardisation statistics come from the training scores alone (contract)."""
    c = M.Combiner(["a", "b"]).fit({"a": np.array([0.0, 2.0]), "b": np.array([10.0, 30.0])})
    out = c.combine({"a": np.array([1.0, 5.0]), "b": np.array([20.0, 20.0])})
    assert np.allclose(out, [0.0, 4.0])  # (1-1)/1, (5-1)/1 against (20-20)/10


def test_auroc():
    """Perfect ranking 1, reversed 0, constant 0.5, one empty class nan."""
    y = np.array([0, 0, 1, 1])
    assert M.auroc(np.array([1, 2, 3, 4]), y) == 1.0
    assert M.auroc(np.array([4, 3, 2, 1]), y) == 0.0
    assert M.auroc(np.ones(4), y) == 0.5
    assert np.isnan(M.auroc(np.ones(4), np.zeros(4)))
