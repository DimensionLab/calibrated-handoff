"""The world-model interface (WP2).

    z = encode(x, cond);  z_1..z_n = dream(z, n, cond);  x_hat = decode(z)

``x`` is a batch of fields (B, C, *spatial) in physical units, ``cond``
the episode parameters (B, P) in physical units (the monitors and the
model may know the forcing and the viscosity; they may not know the
solver's future). For the field-space models (FNO, U-Net) the latent is
the normalised field and encode/decode are affine. For the latent model
it is a coarse feature map and only ``dream`` runs per step; ``decode``
is paid when a state is handed over or audited.

Models are dimension-generic: the number of spatial axes is a
constructor argument and every layer is periodic, as the realities are.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import torch
from torch import nn


@runtime_checkable
class WorldModel(Protocol):
    members: int

    def encode(self, x: torch.Tensor, cond: torch.Tensor | None = None) -> torch.Tensor: ...

    def dream(self, z: torch.Tensor, n: int, cond: torch.Tensor | None = None) -> torch.Tensor: ...

    def decode(self, z: torch.Tensor) -> torch.Tensor: ...


def conv(ndim: int, c_in: int, c_out: int, kernel: int = 1, stride: int = 1) -> nn.Module:
    """A periodic convolution in 1 or 2 dimensions."""
    cls = {1: nn.Conv1d, 2: nn.Conv2d}[ndim]
    return cls(c_in, c_out, kernel, stride=stride, padding=kernel // 2, padding_mode="circular")


class Normaliser(nn.Module):
    """Fixed affine maps between physical and model units.

    ``field_scale`` is the standard deviation of the training fields
    (set from the training split only, by ``fit``); the parameters are
    mapped from their protocol range to [-1, 1]. Both are buffers, so a
    checkpoint carries the units it was trained in.
    """

    def __init__(self, param_ranges: list[tuple[float, float]]):
        super().__init__()
        r = torch.tensor(param_ranges, dtype=torch.float32).reshape(-1, 2)
        self.register_buffer("field_scale", torch.ones(()))
        self.register_buffer("p_mid", r.mean(dim=1))
        self.register_buffer("p_half", (r[:, 1] - r[:, 0]) / 2)

    def fit(self, x_train: torch.Tensor) -> None:
        self.field_scale.copy_(x_train.float().std())

    def field(self, x: torch.Tensor) -> torch.Tensor:
        return x / self.field_scale

    def unfield(self, y: torch.Tensor) -> torch.Tensor:
        return y * self.field_scale

    def cond_channels(self, cond: torch.Tensor | None, like: torch.Tensor) -> torch.Tensor | None:
        """Parameters as constant channels (B, P, *spatial)."""
        if self.p_mid.numel() == 0:
            return None
        if cond is None:
            raise ValueError("this model was built with parameters; pass cond")
        c = (cond - self.p_mid) / self.p_half
        return c.reshape(*c.shape, *([1] * (like.ndim - 2))).expand(-1, -1, *like.shape[2:])


class FieldModel(nn.Module):
    """Shared wrapper of the field-space models: residual one-step map in
    normalised units, x_{t+1} = x_t + net([x_t, cond])."""

    members = 1

    def __init__(self, ndim: int, channels: int, param_ranges: list[tuple[float, float]]):
        super().__init__()
        self.ndim, self.channels = ndim, channels
        self.norm = Normaliser(param_ranges)
        self.n_cond = len(param_ranges)

    def net(self, h: torch.Tensor) -> torch.Tensor:  # (B, C + P, ...) -> (B, C, ...)
        raise NotImplementedError

    def encode(self, x, cond=None):
        return self.norm.field(x)

    def decode(self, z):
        return self.norm.unfield(z)

    def step(self, z, cond=None):
        c = self.norm.cond_channels(cond, z)
        return z + self.net(z if c is None else torch.cat([z, c], dim=1))

    def dream(self, z, n, cond=None):
        out = []
        for _ in range(n):
            z = self.step(z, cond)
            out.append(z)
        return torch.stack(out)
