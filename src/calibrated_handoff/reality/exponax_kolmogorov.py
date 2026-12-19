"""2D Kolmogorov flow in vorticity form (WP1).

    w_t + (u . grad) w = nu lap(w) + lambda w + f,

on the periodic square [0, 2 pi)^2, with u the velocity of the
streamfunction of w, a linear drag lambda < 0 that removes the energy
the inverse cascade piles up at the box scale, and a sinusoidal body
force on wavenumber ``injection_mode``. The episode parameters are the
viscosity nu (``diffusivity``) and the forcing amplitude
(``injection_scale``).
"""

from __future__ import annotations

from ._exponax import ExponaxReality, load_config
from .base import Params


class ExponaxKolmogorov(ExponaxReality):
    name = "kolmogorov"
    num_spatial_dims = 2

    def __init__(self, config=None):
        super().__init__(load_config("kolmogorov") if config is None else config)
        self.drag = float(self.config["drag"])
        self.injection_mode = int(self.config["injection_mode"])

    def _make_stepper(self, p: Params):
        import exponax as ex

        return ex.stepper.KolmogorovFlowVorticity(
            2,
            self.domain_extent,
            self.num_points,
            self.dt,
            diffusivity=p["viscosity"],
            drag=self.drag,
            injection_mode=self.injection_mode,
            injection_scale=p["forcing"],
        )
