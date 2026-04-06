"""
thermal_halo – Lens halo removal for thermal (infrared) cameras.

Thermal camera lenses produce characteristic halo artefacts around bright
heat sources (hot objects, flames, sun glints on glass, etc.).  The halo
appears because the lens PSF has extended wings that redistribute energy from
the bright source into a diffuse ring or glow around it.

This package provides:

- :mod:`thermal_halo.psf`      – parametric PSF models (Gaussian, double-
                                  Gaussian, Moffat)
- :mod:`thermal_halo.detection` – hot-spot / bright-source detection
- :mod:`thermal_halo.removal`   – three halo-removal algorithms
- :mod:`thermal_halo.utils`     – I/O and normalisation helpers
"""

from .psf import GaussianPSF, DoubleGaussianPSF, MoffatPSF, estimate_psf
from .detection import detect_hotspots, HotSpot
from .removal import (
    remove_halo_psf_subtraction,
    remove_halo_morphological,
    remove_halo_wiener,
    remove_halo_combined,
)
from .utils import (
    load_thermal_image,
    save_thermal_image,
    normalise,
    apply_colormap,
)

__all__ = [
    # PSF
    "GaussianPSF",
    "DoubleGaussianPSF",
    "MoffatPSF",
    "estimate_psf",
    # Detection
    "detect_hotspots",
    "HotSpot",
    # Removal
    "remove_halo_psf_subtraction",
    "remove_halo_morphological",
    "remove_halo_wiener",
    "remove_halo_combined",
    # Utils
    "load_thermal_image",
    "save_thermal_image",
    "normalise",
    "apply_colormap",
]

__version__ = "0.1.0"
