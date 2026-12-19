"""Checks for the fixed Fourier codec and the decoded FLOP gate."""

import torch

from calibrated_handoff.models import FNO, FrozenFourierModel
from calibrated_handoff.models.flops import flops_report
from calibrated_handoff.models.frozen_fourier import pretrain_codec
from calibrated_handoff.models.train import TrainConfig, train


def test_frozen_codec_band_and_dynamics_training():
    """Fourier sampling preserves in-band values and drops coarse Nyquist.

    The 1e-6 absolute tolerance is for the f32 FFT of analytic harmonics.
    KS training must update the dynamics and leave the fitted gains exact.
    """
    torch.manual_seed(0)
    model = FrozenFourierModel(1, 1, [], 32, 16, width=4, modes=4, layers=1)
    codec = model.codec
    pretrain_codec(codec, seed=701, steps=500, batch=16, lr=0.01)
    assert not codec.gain.requires_grad
    torch.testing.assert_close(codec.gain, torch.ones_like(codec.gain), atol=2e-4, rtol=0)

    phase = 2 * torch.pi * torch.arange(32, dtype=torch.float64) / 32
    retained = phase.cos().float().reshape(1, 1, 32)
    discarded = (8 * phase).cos().float().reshape(1, 1, 32)
    torch.testing.assert_close(codec.encode(discarded), torch.zeros(1, 1, 16), atol=1e-6, rtol=0)
    recon = codec.decode(codec.encode(retained))
    torch.testing.assert_close(recon, retained * codec.gain[1].square(), atol=1e-6, rtol=0)

    gain = codec.gain.detach().clone()
    inputs = torch.stack([retained, 0.9 * retained], dim=1)
    encoded = codec.encode(inputs)
    weight = model.dynamics.lift.weight.detach().clone()
    train(model.dynamics, encoded, None, TrainConfig(steps=2, batch=1))
    assert not torch.equal(model.dynamics.lift.weight, weight)
    assert torch.equal(codec.gain, gain)
    z = model.encode(retained)
    assert model.decode(model.dream(z, 2)).shape == (2, 1, 1, 32)


def test_decoded_flop_gate():
    """The WP2 10x gate includes both FFTs and the decoder's 64 mode gains."""
    ranges = [(0.75, 1.25)]
    dense = flops_report(FNO(1, 1, ranges, width=48, modes=32, layers=4), (256,))
    latent = flops_report(FrozenFourierModel(1, 1, ranges, 256, 128, width=16, modes=48, layers=4), (256,))
    assert dense["flops_per_dreamed_step"] == 11_501_568
    assert latent["flops_per_decode"] == 2.5 * (128 * 7 + 256 * 8) + 2 * 64
    assert 10 * (latent["flops_per_dreamed_step"] + latent["flops_per_decode"]) <= dense["flops_per_dreamed_step"]
