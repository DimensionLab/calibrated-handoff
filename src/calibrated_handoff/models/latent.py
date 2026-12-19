"""Latent world model: encoder, latent dynamics, decoder (WP2).

The economics of the paper are measured against a solver that is already
at the memory-bandwidth ceiling, where a dense operator on the full grid
does not pay. The latent model is the one candidate that could: it steps
a feature map ``reduction`` times coarser per axis and only decodes when
a state is handed over or audited, so the per-step cost is that of
``dynamics`` alone.

Training (``latent_losses``) follows the joint-embedding predictive
idea (Assran et al., arXiv:2301.08243) in the simplest form that does
not collapse: the dynamics predicts the *encoding of the next true
state* (target detached), and a reconstruction term ties the latent to
the field, which is what rules out the constant-latent solution without
a second, slowly updated encoder.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from .base import Normaliser, conv
from .unet import Block


class LatentModel(nn.Module):
    members = 1

    def __init__(self, ndim: int, channels: int, param_ranges, latent_channels: int = 16, reduction: int = 4, width: int = 32, dyn_layers: int = 3):
        super().__init__()
        if reduction < 1 or reduction & (reduction - 1):
            raise ValueError("reduction must be a power of two")
        self.ndim, self.channels = ndim, channels
        self.latent_channels, self.reduction, self.width = latent_channels, reduction, width
        self.norm = Normaliser(param_ranges)
        self.n_cond = len(param_ranges)
        levels = int(math.log2(reduction))
        enc, c = [Block(ndim, channels, width)], width
        for _ in range(levels):
            enc += [conv(ndim, c, c, 3, stride=2), Block(ndim, c, c)]
        enc.append(conv(ndim, c, latent_channels))
        self.encoder = nn.Sequential(*enc)
        dec = [conv(ndim, latent_channels, width, 3)]
        for _ in range(levels):
            dec += [nn.Upsample(scale_factor=2, mode="nearest"), Block(ndim, width, width)]
        dec.append(conv(ndim, width, channels))
        self.decoder = nn.Sequential(*dec)
        dyn, c = [], latent_channels + self.n_cond
        for _ in range(dyn_layers):
            dyn += [conv(ndim, c, width, 3), nn.GELU()]
            c = width
        dyn.append(conv(ndim, width, latent_channels))
        self.dynamics = nn.Sequential(*dyn)

    def encode(self, x, cond=None):
        return self.encoder(self.norm.field(x))

    def decode(self, z):
        """z: (..., C_latent, *spatial); leading axes (time, batch) are kept."""
        lead = z.shape[: z.ndim - (self.ndim + 1)]
        x = self.norm.unfield(self.decoder(z.reshape(-1, *z.shape[len(lead) :])))
        return x.reshape(*lead, *x.shape[1:])

    def step(self, z, cond=None):
        c = self.norm.cond_channels(cond, z)
        return z + self.dynamics(z if c is None else torch.cat([z, c], dim=1))

    def dream(self, z, n, cond=None):
        out = []
        for _ in range(n):
            z = self.step(z, cond)
            out.append(z)
        return torch.stack(out)


def latent_losses(model: LatentModel, x: torch.Tensor, cond: torch.Tensor | None) -> dict[str, torch.Tensor]:
    """Losses on a window x of shape (B, K + 1, C, *spatial), physical units.

    ``predict``: latent prediction against the detached encoding of the
    true next states, unrolled over the window. ``reconstruct``: decoder
    of the encoder on every frame. ``decoded``: the unrolled latent,
    decoded, against the true fields; this is the quantity the handoff
    is judged on. All in normalised field units.
    """
    B, K1 = x.shape[:2]
    flat = x.reshape(B * K1, *x.shape[2:])
    z_true = model.encoder(model.norm.field(flat))
    recon = model.decoder(z_true)
    target = model.norm.field(flat)
    z_true = z_true.reshape(B, K1, *z_true.shape[1:])
    target = target.reshape(B, K1, *target.shape[1:])
    z, pred, dec = z_true[:, 0], 0.0, 0.0
    for k in range(1, K1):
        z = model.step(z, cond)
        pred = pred + torch.mean((z - z_true[:, k].detach()) ** 2)
        dec = dec + torch.mean((model.decoder(z) - target[:, k]) ** 2)
    return {
        "predict": pred / (K1 - 1),
        "reconstruct": torch.mean((recon - target.reshape_as(recon)) ** 2),
        "decoded": dec / (K1 - 1),
    }
