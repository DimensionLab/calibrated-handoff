"""1D Kuramoto-Sivashinsky reality (WP1).

    u_t + u u_x + u_xx + nu u_xxxx = 0,   x in [0, L) periodic,

in the conservative ("fluid dynamics") form, which conserves the mean of
u. The episode parameter is the hyperviscosity nu (Exponax
``fourth_order_scale``); at fixed L, changing nu is equivalent to
changing the domain length to L / sqrt(nu), the one parameter of the
rescaled equation.
"""

from __future__ import annotations

from ._exponax import ExponaxReality, load_config
from .base import Params


class ExponaxKS(ExponaxReality):
    name = "ks"
    num_spatial_dims = 1

    def __init__(self, config=None):
        super().__init__(load_config("ks") if config is None else config)

    def _make_stepper(self, p: Params):
        import exponax as ex

        return ex.stepper.KuramotoSivashinskyConservative(
            1,
            self.domain_extent,
            self.num_points,
            self.dt,
            fourth_order_scale=p["hyperviscosity"],
        )
