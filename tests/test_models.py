"""CPU smoke tests on synthetic data with a known answer, small enough
for CI, that a broken model or training loop cannot pass.

The synthetic problem is a travelling wave on a periodic line,
u(x, t + 1) = u(x - c, t), with the speed c as the episode parameter.
The persistence forecast (predict no change) is the reference: its
one-step relative L2 error is computed in the test, and a model that
learned anything must beat it by a stated factor.
"""

import numpy as np
import pytest
import torch

from calibrated_handoff.models import FNO, MODELS, Ensemble, LatentModel, UNet, WorldModel
from calibrated_handoff.models.flops import count_flops, flops_report
from calibrated_handoff.models.train import TrainConfig, rollout_rel_l2, train

N = 64
RANGES = [(1.0, 3.0)]


def waves(n_episodes: int, frames: int, seed: int):
    rng = np.random.default_rng(seed)
    x = np.arange(N)
    c = rng.uniform(*RANGES[0], size=n_episodes)
    out = np.zeros((n_episodes, frames + 1, 1, N), dtype=np.float32)
    for e in range(n_episodes):
        for k in (1, 2, 3):
            a, ph = rng.normal(), rng.uniform(0, 2 * np.pi)
            for t in range(frames + 1):
                out[e, t, 0] += a * np.sin(2 * np.pi * k * (x - c[e] * t) / N + ph)
    return out, c[:, None].astype(np.float32)


def make(name: str, ndim: int = 1):
    kw = {"fno": dict(width=16, modes=8, layers=3), "unet": dict(width=12), "latent": dict(latent_channels=8, reduction=4, width=16)}[name]
    return MODELS[name](ndim, 1, RANGES, **kw)


@pytest.mark.parametrize("name", ["fno", "unet", "latent"])
def test_learns_travelling_wave(name):
    """Expected: one-step relative L2 error on held-out episodes below
    half the persistence error after 400 CPU steps. Source: the map is a
    parameter-dependent shift of three Fourier modes, exactly
    representable by all three architectures; half of persistence is a
    loose bar that an untrained or mis-wired model (error at or above
    persistence) cannot meet. Observed values are printed."""
    torch.manual_seed(0)
    xtr, ctr = waves(48, 12, seed=0)
    xte, cte = waves(16, 12, seed=1)
    model = make(name)
    assert isinstance(model, WorldModel)
    hist = train(model, xtr, ctr, TrainConfig(mode="one_step", unroll=2, steps=400, batch=32, lr=3e-3, seed=0))
    err = rollout_rel_l2(model, xte, cte, n=1).mean()
    persistence = np.mean(np.linalg.norm((xte[:, 0] - xte[:, 1]).reshape(16, -1), axis=1) / np.linalg.norm(xte[:, 1].reshape(16, -1), axis=1))
    print(f"{name}: one-step rel L2 {err:.4f}, persistence {persistence:.4f}, loss {hist[0]:.3e} -> {hist[-1]:.3e}")
    assert hist[-1] < hist[0]
    assert err < 0.5 * persistence


@pytest.mark.parametrize("mode,K", [("pushforward", 3), ("unrolled", 3)])
def test_multi_step_modes_reduce_loss(mode, K):
    """Pushforward and unrolled training run and reduce their own loss
    (expected: final loss below a tenth of the initial one in 300 steps
    on the travelling wave, a far easier bar than the one above)."""
    torch.manual_seed(0)
    xtr, ctr = waves(32, 12, seed=0)
    hist = train(make("fno"), xtr, ctr, TrainConfig(mode=mode, unroll=K, steps=300, batch=32, lr=3e-3, seed=0))
    assert hist[-1] < 0.1 * hist[0]


def test_training_is_deterministic():
    """Same seed, same weights (exact, CPU)."""
    xtr, ctr = waves(8, 6, seed=0)
    ws = []
    for _ in range(2):
        torch.manual_seed(5)
        m = make("fno")
        train(m, xtr, ctr, TrainConfig(steps=20, batch=8, seed=3))
        ws.append(torch.cat([p.detach().flatten() for p in m.parameters()]))
    assert torch.equal(ws[0], ws[1])


@pytest.mark.parametrize("name", ["fno", "unet", "latent"])
@pytest.mark.parametrize("ndim", [1, 2])
def test_shapes(name, ndim):
    """encode / dream / decode shapes in 1D and 2D; the latent model's
    feature map is ``reduction`` times coarser per axis."""
    model = make(name, ndim)
    spatial = (32,) * ndim
    x, cond = torch.randn(3, 1, *spatial), torch.tensor([[1.5], [2.0], [2.5]])
    z = model.encode(x, cond)
    d = model.dream(z, 4, cond)
    assert d.shape == (4, *z.shape)
    assert model.decode(d[-1]).shape == x.shape
    if name == "latent":
        assert z.shape == (3, 8, *(s // 4 for s in spatial))


def test_ensemble_members_differ_and_stack():
    """Contract: members get distinct seeds and outputs stack along the member axis."""
    ens = Ensemble(lambda: make("fno"), members=3, seed=0)
    assert ens.members == 3 and isinstance(ens, WorldModel)
    x, cond = torch.randn(2, 1, N), torch.tensor([[1.5], [2.5]])
    f = ens.dream_fields(x, 5, cond)
    assert f.shape == (3, 5, 2, 1, N)
    assert not torch.allclose(f[0], f[1])
    same = Ensemble(lambda: make("fno"), members=3, seed=0).dream_fields(x, 5, cond)
    other = Ensemble(lambda: make("fno"), members=3, seed=1).dream_fields(x, 5, cond)
    assert torch.equal(f, same) and not torch.allclose(f, other)
    e = rollout_rel_l2(ens, torch.randn(4, 6, 1, N), torch.full((4, 1), 2.0), n=5)
    assert e.shape == (3, 4, 5)


def test_flops_convention_by_hand():
    """A 1D convolution with kernel 3, 4 -> 8 channels on 32 points is
    32 * 8 * 4 * 3 = 3072 multiply-accumulates, 6144 flops under the
    stated convention (exact)."""
    c = torch.nn.Conv1d(4, 8, 3, padding=1, padding_mode="circular")
    assert count_flops(c, torch.zeros(1, 4, 32)) == 6144


def test_latent_step_is_cheaper_than_fno_step():
    """The latent model steps a map 4x coarser, so at equal width its
    per-step count must be below the FNO's; the plan's 10x target is for
    the protocol configurations and is reported by the fit script, not
    asserted here."""
    f = flops_report(FNO(1, 1, RANGES, width=32, modes=16, layers=4), (256,))
    l = flops_report(LatentModel(1, 1, RANGES, latent_channels=16, reduction=4, width=32), (256,))
    u = flops_report(UNet(1, 1, RANGES, width=16), (256,))
    assert 0 < l["flops_per_dreamed_step"] < f["flops_per_dreamed_step"]
    assert l["flops_per_decode"] > 0 and f["flops_per_decode"] == 0 and u["flops_per_decode"] == 0
