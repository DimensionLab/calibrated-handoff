"""A small periodic U-Net (Ronneberger et al., arXiv:1505.04597), 1D and 2D.

Two resolution levels below the input, circular padding everywhere,
strided convolutions down and nearest upsampling plus convolution up
(no transposed convolutions: they print a checkerboard on a periodic
field).
"""

from __future__ import annotations

import torch
from torch import nn

from .base import FieldModel, conv


class Block(nn.Module):
    def __init__(self, ndim: int, c_in: int, c_out: int):
        super().__init__()
        self.a, self.b = conv(ndim, c_in, c_out, 3), conv(ndim, c_out, c_out, 3)

    def forward(self, x):
        return torch.nn.functional.gelu(self.b(torch.nn.functional.gelu(self.a(x))))


class UNet(FieldModel):
    def __init__(self, ndim: int, channels: int, param_ranges, width: int = 24):
        super().__init__(ndim, channels, param_ranges)
        w = width
        self.width = width
        self.inc = Block(ndim, channels + self.n_cond, w)
        self.down1, self.enc1 = conv(ndim, w, 2 * w, 3, stride=2), Block(ndim, 2 * w, 2 * w)
        self.down2, self.enc2 = conv(ndim, 2 * w, 4 * w, 3, stride=2), Block(ndim, 4 * w, 4 * w)
        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.dec1 = Block(ndim, 4 * w + 2 * w, 2 * w)
        self.dec0 = Block(ndim, 2 * w + w, w)
        self.out = conv(ndim, w, channels)

    def net(self, h):
        h0 = self.inc(h)
        h1 = self.enc1(self.down1(h0))
        h2 = self.enc2(self.down2(h1))
        u1 = self.dec1(torch.cat([self.up(h2), h1], dim=1))
        u0 = self.dec0(torch.cat([self.up(u1), h0], dim=1))
        return self.out(u0)
