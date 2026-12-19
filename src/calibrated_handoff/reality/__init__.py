"""Realities: solvers behind one interface (WP1)."""

from .base import Cost, Params, Reality, State, from_torch, rel_l2, to_torch
from .exponax_kolmogorov import ExponaxKolmogorov
from .exponax_ks import ExponaxKS

REALITIES = {"ks": ExponaxKS, "kolmogorov": ExponaxKolmogorov}

__all__ = [
    "Cost",
    "Params",
    "Reality",
    "State",
    "ExponaxKS",
    "ExponaxKolmogorov",
    "REALITIES",
    "from_torch",
    "to_torch",
    "rel_l2",
]
