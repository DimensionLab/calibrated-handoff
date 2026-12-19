"""Fourier neural operator (Li et al., arXiv:2010.08895), 1D and 2D.

Written from the paper: lift, L Fourier layers (a learned linear map on
the lowest ``modes`` Fourier coefficients plus a pointwise linear skip,
then GELU), project. No code was taken from another implementation.
"""

from __future__ import annotations

import torch
from torch import nn

from .base import FieldModel, conv


class SpectralConv(nn.Module):
    """Linear map on the retained Fourier modes, zero elsewhere.

    1D keeps wavenumbers 0..modes-1 of the real FFT. 2D keeps the two
    corners (low |kx| of either sign, ky in 0..modes-1) of the real FFT,
    which together hold every mode with |kx|, |ky| < modes.
    """

    def __init__(self, ndim: int, width: int, modes: int):
        super().__init__()
        self.ndim, self.width, self.modes = ndim, width, modes
        blocks = 1 if ndim == 1 else 2
        shape = (blocks, width, width) + (modes,) * ndim
        scale = 1.0 / (width * width)
        self.weight = nn.Parameter(scale * torch.randn(*shape, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = torch.view_as_complex(self.weight)
        m = self.modes
        if self.ndim == 1:
            xf = torch.fft.rfft(x, dim=-1)
            out = torch.zeros_like(xf)
            out[..., :m] = torch.einsum("bik,iok->bok", xf[..., :m], w[0])
            return torch.fft.irfft(out, n=x.shape[-1], dim=-1)
        xf = torch.fft.rfft2(x, dim=(-2, -1))
        out = torch.zeros_like(xf)
        out[..., :m, :m] = torch.einsum("bikl,iokl->bokl", xf[..., :m, :m], w[0])
        out[..., -m:, :m] = torch.einsum("bikl,iokl->bokl", xf[..., -m:, :m], w[1])
        return torch.fft.irfft2(out, s=x.shape[-2:], dim=(-2, -1))


class FNO(FieldModel):
    def __init__(self, ndim: int, channels: int, param_ranges, width: int = 32, modes: int = 24, layers: int = 4):
        super().__init__(ndim, channels, param_ranges)
        self.width, self.modes, self.layers = width, modes, layers
        self.lift = conv(ndim, channels + self.n_cond, width)
        self.spectral = nn.ModuleList(SpectralConv(ndim, width, modes) for _ in range(layers))
        self.skip = nn.ModuleList(conv(ndim, width, width) for _ in range(layers))
        self.project = nn.Sequential(conv(ndim, width, 2 * width), nn.GELU(), conv(ndim, 2 * width, channels))

    def net(self, h):
        h = self.lift(h)
        for i, (s, k) in enumerate(zip(self.spectral, self.skip)):
            h = s(h) + k(h)
            if i < self.layers - 1:
                h = torch.nn.functional.gelu(h)
        return self.project(h)
