"""Synthetic checks of the §7.3 candidate and stopping-time policies."""

import numpy as np

from calibrated_handoff import acquisition as A


def test_al_picks_largest_mean_variance():
    """The symmetric ±[1, 3, 2] member offsets give variances 1, 9, 4."""
    half = np.broadcast_to(np.array([1., 3., 2.])[None, :, None, None], (4, 3, 1, 8))
    ids, tau = A.al_ensemble_variance(np.stack([-half, half]), 2)
    np.testing.assert_array_equal(ids, [1, 2])
    np.testing.assert_array_equal(tau, [0, 0])


def test_difficulty_weights_and_sampling():
    """§7.3 weights candidates by their bin's mean error, not by bin mass."""
    pool_nu = [0.76, 0.80, 0.90, 1.0, 1.10, 1.20]
    errors = [1., 5., 2., 4., 7., 8.]  # bin means 3, 2, 4, 7, 8
    candidates = [0.75, 0.78, 0.92, 1.25]
    limits = (0.75, 1.25)
    np.testing.assert_allclose(A.difficulty_probabilities(candidates, pool_nu, errors, limits),
                               np.array([3, 3, 2, 8]) / 16, rtol=0, atol=1e-15)
    ids, tau = A.difficulty_biased(candidates, pool_nu, errors, limits, 3, np.random.default_rng(4))
    assert len(set(ids)) == 3
    np.testing.assert_array_equal(tau, [0, 0, 0])


def test_uniform_time_uses_first_candidates_and_includes_endpoints():
    """§7.3 uses the same candidates as random and integer times 0 through 32."""
    count, frames = 256, 32
    ids, tau = A.uniform_time(count, frames, np.random.default_rng(0))
    np.testing.assert_array_equal(ids, A.random(count)[0])
    assert np.issubdtype(tau.dtype, np.integer)
    assert tau.min() == 0 and tau.max() == frames
