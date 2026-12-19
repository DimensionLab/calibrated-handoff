"""Periodic functional autoencoder and latent FNO for the KS selection run.

The codec learns on analytic Fourier series and is frozen for KS. The
latent is a scalar field on a smaller grid, so the existing FNO operates
on cached encodings with the same parameter conditioning as the dense FNO.
"""

from __future__ import annotations

import torch
from torch import nn

from .fno import FNO


class FourierResample(nn.Module):
    """Evaluate retained modes on a periodic grid, excluding coarse Nyquist."""

    def __init__(self, field_points: int, latent_points: int):
        super().__init__()
        if latent_points < 4 or latent_points >= field_points or latent_points % 2 or field_points % 2:
            raise ValueError("expected even grid sizes with 4 <= latent_points < field_points")
        self.field_points = field_points
        self.latent_points = latent_points
        self.gain = nn.Parameter(torch.full((latent_points // 2,), 0.8), requires_grad=False)

    def forward(self, x: torch.Tensor, points: int) -> torch.Tensor:
        coeffs = torch.fft.rfft(x, dim=-1, norm="forward")[..., : self.gain.numel()]
        return torch.fft.irfft(coeffs * self.gain, n=points, dim=-1, norm="forward")

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.field_points:
            raise ValueError(f"expected {self.field_points} field points")
        return self(x, self.latent_points)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        if z.shape[-1] != self.latent_points:
            raise ValueError(f"expected {self.latent_points} latent points")
        return self(z, self.field_points)


def pretrain_codec(codec: FourierResample, *, seed: int, steps: int, batch: int, lr: float) -> None:
    """Fit tied analysis/synthesis gains using clean periodic functions only."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    points = codec.field_points
    k = torch.arange(points // 2 + 1, dtype=torch.float32)
    codec.gain.requires_grad_(True)
    try:
        opt = torch.optim.AdamW([codec.gain], lr=lr, weight_decay=0.0)
        for _ in range(steps):
            slope = torch.rand(batch, 1, 1, generator=gen) * 1.5 + 0.5
            coeffs = torch.randn(batch, 1, k.numel(), 2, generator=gen)
            coeffs = torch.view_as_complex(coeffs) * (1 + k / 8) ** -slope
            field = torch.fft.irfft(coeffs, n=points, dim=-1).to(codec.gain.device)
            error = (codec.decode(codec.encode(field)) - field).square().sum(dim=-1)
            loss = (error / field.square().sum(dim=-1)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    finally:
        codec.gain.requires_grad_(False)
        codec.gain.grad = None


class FrozenFourierModel(nn.Module):
    members = 1
    ndim = 1

    def __init__(self, ndim: int, channels: int, param_ranges, field_points: int, latent_points: int, **fno):
        super().__init__()
        if ndim != 1 or channels != 1:
            raise ValueError("the frozen Fourier model expects a 1D scalar field")
        self.channels = channels
        self.codec = FourierResample(field_points, latent_points)
        self.dynamics = FNO(ndim, channels, param_ranges, **fno)
        self.n_cond = self.dynamics.n_cond

    def encode(self, x, cond=None):
        return self.dynamics.encode(self.codec.encode(x), cond)

    def step(self, z, cond=None):
        return self.dynamics.step(z, cond)

    def dream(self, z, n, cond=None):
        return self.dynamics.dream(z, n, cond)

    def decode(self, z):
        return self.codec.decode(self.dynamics.decode(z))
