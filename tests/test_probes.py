"""Core analytic and synthetic guards for the preregistered CL9 study."""

import numpy as np
import pytest

from calibrated_handoff import protocol
from calibrated_handoff.data import episode_seed
from calibrated_handoff.probes import fit_ridge, observables, r2, shuffled_targets


def test_ks_observables():
    """Fourier differentiation and peak amplitude match two in-band sinusoids to 1e-12 relative."""
    extent = 100.0
    amp = np.array([0.75, 3.0])
    k = (2 * np.pi / extent) * np.array([5, 11])
    x = extent * np.arange(256) / 256
    u = amp[:, None] * np.sin(k[:, None] * x)
    expected = np.stack([amp**2 / 4, (amp * k)**2 / 2, amp], axis=-1)
    np.testing.assert_allclose(np.exp(observables(u, extent)), expected, rtol=1e-12, atol=0)


def test_readout_and_shuffled_control():
    """A low-noise planted linear readout exceeds 0.99 R²; breaking episode alignment yields |R²| < 0.03."""
    rng = np.random.default_rng(42)
    weights = rng.normal(size=(8, 3))

    def generate(n):
        x = rng.normal(size=(n, 16, 8))
        y = x @ weights + 0.01 * rng.normal(size=(n, 16, 3))
        return x, y

    train, yt = generate(128)
    selection, ys = generate(64)
    test, yp = generate(64)
    probe = fit_ridge(train, yt, selection, ys)
    shuffled = fit_ridge(train, shuffled_targets(yt, rng), selection, shuffled_targets(ys, rng))
    assert np.all(r2(yp, probe.predict(test)) > 0.99)
    assert np.all(np.abs(r2(yp, shuffled.predict(test))) < 0.03)
    # The shuffle must keep a full synthetic trajectory intact.
    tags = np.arange(128 * 16).reshape(128, 16, 1)
    np.testing.assert_array_equal(np.sort(shuffled_targets(tags, rng), axis=0), tags)


def test_probe_seed_range_is_disjoint():
    """Every permitted probe seed is disjoint even from the endpoints of the full 100-round namespaces."""
    first, last = episode_seed("probe", 0), episode_seed("probe", 999_999)
    for split in protocol.constants()["seed_namespaces"].keys() - {"probe"}:
        max_round = 99 if split in {"train", "calibration"} else 0
        lo, hi = episode_seed(split, 0), episode_seed(split, 999_999, max_round)
        assert last < lo or hi < first
    with pytest.raises(ValueError, match="probe split has no rounds"):
        episode_seed("probe", 0, 1)
