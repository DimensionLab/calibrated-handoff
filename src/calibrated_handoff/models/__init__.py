"""World models: FNO, U-Net, latent, ensembles (WP2)."""

from .base import WorldModel
from .ensemble import Ensemble
from .fno import FNO
from .frozen_fourier import FrozenFourierModel
from .latent import LatentModel, latent_losses
from .unet import UNet

MODELS = {"fno": FNO, "unet": UNet, "latent": LatentModel, "frozen-fourier": FrozenFourierModel}

__all__ = ["WorldModel", "Ensemble", "FNO", "UNet", "LatentModel", "FrozenFourierModel", "latent_losses", "MODELS"]
