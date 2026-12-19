"""Analytic floating-point operation counts per dreamed step (WP2).

These are counts under a stated convention, not measurements; wall
clock is measured separately (WP8). Convention:

- a real multiply-accumulate is 2 flops (convolutions, linear maps);
- a complex multiply-accumulate is 8 flops (spectral weights);
- a real-to-complex FFT of N points, or its inverse, is 2.5 N log2 N
  flops per channel (N/2 log2 N radix-2 butterflies of one complex
  multiply and two complex adds, 10 flops, halved for real input);
- activations, additions of skips, normalisation and upsampling are not
  counted (they are O(N) with a small constant).

The count is taken by running the module once with forward hooks, so it
follows the code path actually executed.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from .fno import SpectralConv
from .frozen_fourier import FourierResample

CONVENTION = "real MAC 2, complex MAC 8, rFFT 2.5 N log2 N per channel, real gain on complex mode 2; activations not counted"


def count_flops(module: nn.Module, *inputs) -> int:
    total = 0

    def conv_hook(m, inp, out):
        nonlocal total
        total += 2 * out[0].numel() * (m.in_channels // m.groups) * math.prod(m.kernel_size)

    def linear_hook(m, inp, out):
        nonlocal total
        total += 2 * out[0].numel() * m.in_features

    def spectral_hook(m, inp, out):
        nonlocal total
        n = math.prod(inp[0].shape[2:])
        total += 2 * int(2.5 * n * math.log2(n)) * m.width  # forward and inverse FFT
        blocks = 1 if m.ndim == 1 else 2
        total += 8 * blocks * m.width * m.width * m.modes**m.ndim

    def resample_hook(m, inp, out):
        nonlocal total
        x, points = inp
        channels = x[0].numel() // x.shape[-1]
        fft = sum(int(2.5 * n * math.log2(n)) for n in (x.shape[-1], points))
        total += channels * (fft + 2 * m.gain.numel())

    hooks = []
    for m in module.modules():
        if isinstance(m, (nn.Conv1d, nn.Conv2d)):
            hooks.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(linear_hook))
        elif isinstance(m, SpectralConv):
            hooks.append(m.register_forward_hook(spectral_hook))
        elif isinstance(m, FourierResample):
            hooks.append(m.register_forward_hook(resample_hook))
    try:
        with torch.no_grad():
            module(*inputs)
    finally:
        for h in hooks:
            h.remove()
    return int(total)


class _Call(nn.Module):
    def __init__(self, model, method):
        super().__init__()
        self.model, self.method = model, method

    def forward(self, *a):
        return getattr(self.model, self.method)(*a)


def flops_report(model: nn.Module, spatial: tuple[int, ...]) -> dict:
    """Per-member flops of one dreamed step and of one decode, for one
    sample on a grid of ``spatial`` points."""
    x = torch.zeros(1, model.channels, *spatial)
    cond = torch.zeros(1, model.n_cond) if model.n_cond else None
    was_training = model.training
    model.eval()
    with torch.no_grad():
        z = model.encode(x, cond)
    out = {
        "flops_per_dreamed_step": count_flops(_Call(model, "step"), z, cond),
        "flops_per_decode": count_flops(_Call(model, "decode"), z),
        "parameters": sum(p.numel() for p in model.parameters()),
        "convention": CONVENTION,
    }
    model.train(was_training)
    return out
