"""Guard the training window and grid of the early-scaled M1 development policy for KS."""
import numpy as np

from calibrated_handoff import monitors_eval as ev
from calibrated_handoff.monitors import EnsembleSpread


def test_ks_m1_scale_and_thresholds():
    """The early-scaled M1 fit uses all training episodes, steps 1–8, then a fixed 0.01 grid."""
    early = np.arange(16, dtype=float).reshape(2, 8)
    train = np.c_[early, np.full((2, 56), 1e6)]
    name = EnsembleSpread.name
    scale = ev.ks_m1_scale({name: train})
    np.testing.assert_allclose(scale.combine({name: early}),
                               (early - early.mean()) / early.std(), atol=1e-12)
    assert np.isneginf(ev.KS_M1_GRID[0])
    np.testing.assert_array_equal(ev.KS_M1_GRID[1:], np.arange(-300, 3001) / 100)
