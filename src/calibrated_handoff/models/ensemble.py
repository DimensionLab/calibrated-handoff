"""Small ensembles of world models (WP2).

Members share the architecture and the data and differ in the
initialisation seed and the order of the minibatches. Their
disagreement is monitor M1 (WP3). Every tensor an ensemble returns has
the member axis first.
"""

from __future__ import annotations

from typing import Callable

import torch
from torch import nn


def member_seed(run_seed: int, member: int) -> int:
    """Member m of run seed s uses 1000 s + m, so two run seeds never
    share a member."""
    return 1000 * int(run_seed) + int(member)


class Ensemble(nn.Module):
    def __init__(self, make_member: Callable[[], nn.Module], members: int = 4, seed: int = 0):
        super().__init__()
        models = []
        for m in range(members):
            torch.manual_seed(member_seed(seed, m))
            models.append(make_member())
        self.models = nn.ModuleList(models)
        self.seed = seed

    @property
    def members(self) -> int:
        return len(self.models)

    def encode(self, x, cond=None):
        return torch.stack([m.encode(x, cond) for m in self.models])

    def dream(self, z, n, cond=None):
        """z: (M, B, ...) -> (M, n, B, ...)."""
        return torch.stack([m.dream(z[i], n, cond) for i, m in enumerate(self.models)])

    def decode(self, z):
        """z: (M, ..., C_latent, *spatial) with any axes (time, batch)
        between the member axis and the channel axis."""
        out = []
        for i, m in enumerate(self.models):
            zi = z[i]
            lead = zi.shape[: zi.ndim - (m.ndim + 1)]
            x = m.decode(zi.reshape(-1, *zi.shape[len(lead) :]))
            out.append(x.reshape(*lead, *x.shape[1:]))
        return torch.stack(out)

    @torch.no_grad()
    def dream_fields(self, x, n, cond=None):
        """Decoded dream of every member, physical units: (M, n, B, C, *spatial)."""
        return self.decode(self.dream(self.encode(x, cond), n, cond))
