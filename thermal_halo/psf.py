"""
PSF (Point Spread Function) models for thermal camera lenses.

Thermal camera lenses are typically simple germanium or chalcogenide optics
with significant residual aberrations and diffraction.  Their PSF can be
modelled as a sum of two Gaussians (a narrow core plus a broad halo term)
or as a Moffat profile (which captures the power-law wing behaviour seen in
real optics better than a single Gaussian).

All PSF objects implement a common interface::

    psf_array = psf.kernel(size)   # returns a (size, size) numpy array
    psf_array = psf.kernel_fft(shape)  # returns a pre-shifted complex FFT

Usage
-----
>>> psf = DoubleGaussianPSF(sigma_core=1.5, sigma_halo=8.0, halo_fraction=0.25)
>>> k = psf.kernel(size=64)
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter
from scipy.optimize import curve_fit


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _grid(size: int) -> tuple[NDArray, NDArray]:
    """Return (Y, X) coordinate grids centred at (0, 0) for a *size × size* array."""
    half = size // 2
    ax = np.arange(-half, size - half, dtype=np.float64)
    return np.meshgrid(ax, ax, indexing="ij")


def _normalise_kernel(k: NDArray) -> NDArray:
    """Normalise so the kernel sums to 1."""
    return k / k.sum()


# ---------------------------------------------------------------------------
# PSF base class
# ---------------------------------------------------------------------------

class _BasePSF:
    """Abstract base class for PSF models."""

    def kernel(self, size: int = 64) -> NDArray:
        """Return a *size × size* kernel array (sums to 1)."""
        raise NotImplementedError

    def kernel_fft(self, shape: tuple[int, int]) -> NDArray:
        """Return the OTF (Optical Transfer Function) for an image of *shape*.

        The kernel is zero-padded to *shape* and FFT-shifted so DC is at the
        origin, ready for element-wise multiplication in the frequency domain.
        """
        small = self.kernel()
        pad = np.zeros(shape, dtype=np.float64)
        ky, kx = small.shape
        # Place kernel at top-left so that ifftshift puts it at origin
        pad[:ky, :kx] = small
        pad = np.roll(pad, -(ky // 2), axis=0)
        pad = np.roll(pad, -(kx // 2), axis=1)
        return np.fft.fft2(pad)


# ---------------------------------------------------------------------------
# Gaussian PSF
# ---------------------------------------------------------------------------

class GaussianPSF(_BasePSF):
    """Simple isotropic Gaussian PSF.

    Parameters
    ----------
    sigma:
        Standard deviation in pixels.  Larger values = more blurring / wider
        halo.
    """

    def __init__(self, sigma: float = 2.0) -> None:
        if sigma <= 0:
            raise ValueError("sigma must be positive")
        self.sigma = sigma

    def kernel(self, size: int = 64) -> NDArray:
        Y, X = _grid(size)
        k = np.exp(-(X ** 2 + Y ** 2) / (2 * self.sigma ** 2))
        return _normalise_kernel(k)

    def __repr__(self) -> str:
        return f"GaussianPSF(sigma={self.sigma})"


# ---------------------------------------------------------------------------
# Double-Gaussian PSF
# ---------------------------------------------------------------------------

class DoubleGaussianPSF(_BasePSF):
    """Two-component Gaussian PSF: a narrow core plus a wide halo term.

    The PSF is modelled as::

        PSF(r) ∝ (1 - α) · G(r, σ_core) + α · G(r, σ_halo)

    where *α* = ``halo_fraction`` controls the relative weight of the halo
    component and G(r, σ) is a normalised Gaussian.

    This model is widely used for thermal/IR optics because the extended wing
    of the PSF can be captured by a single broad Gaussian.

    Parameters
    ----------
    sigma_core:
        Width of the central (core) Gaussian in pixels.
    sigma_halo:
        Width of the halo Gaussian in pixels.  Should satisfy
        ``sigma_halo > sigma_core``.
    halo_fraction:
        Fraction of total energy contributed by the halo Gaussian (0–1).
        Typical thermal lenses: 0.05–0.35.
    """

    def __init__(
        self,
        sigma_core: float = 1.5,
        sigma_halo: float = 8.0,
        halo_fraction: float = 0.15,
    ) -> None:
        if sigma_core <= 0 or sigma_halo <= 0:
            raise ValueError("sigma values must be positive")
        if not 0.0 <= halo_fraction < 1.0:
            raise ValueError("halo_fraction must be in [0, 1)")
        self.sigma_core = sigma_core
        self.sigma_halo = sigma_halo
        self.halo_fraction = halo_fraction

    def kernel(self, size: int = 64) -> NDArray:
        Y, X = _grid(size)
        r2 = X ** 2 + Y ** 2
        core = np.exp(-r2 / (2 * self.sigma_core ** 2))
        halo = np.exp(-r2 / (2 * self.sigma_halo ** 2))
        alpha = self.halo_fraction
        k = (1 - alpha) * core + alpha * halo
        return _normalise_kernel(k)

    def __repr__(self) -> str:
        return (
            f"DoubleGaussianPSF(sigma_core={self.sigma_core}, "
            f"sigma_halo={self.sigma_halo}, "
            f"halo_fraction={self.halo_fraction})"
        )


# ---------------------------------------------------------------------------
# Moffat PSF
# ---------------------------------------------------------------------------

class MoffatPSF(_BasePSF):
    """Moffat profile PSF.

    The Moffat (Lorentzian-Gaussian hybrid) profile is::

        PSF(r) ∝ (1 + (r / α)²)^(-β)

    It has a Gaussian-like core but power-law wings, which matches the
    scattered-light contribution better than a pure Gaussian for many optical
    systems.

    Parameters
    ----------
    alpha:
        Scale radius in pixels (controls FWHM).
        FWHM = 2 · alpha · sqrt(2^(1/β) − 1).
    beta:
        Power-law index.  β → ∞ gives a Gaussian; β ≈ 1–3 gives a Lorentzian
        / power-law wing.  Typical values for IR optics: 1.5–4.
    """

    def __init__(self, alpha: float = 3.0, beta: float = 2.5) -> None:
        if alpha <= 0:
            raise ValueError("alpha must be positive")
        if beta <= 0.5:
            raise ValueError("beta must be > 0.5 for finite integral")
        self.alpha = alpha
        self.beta = beta

    def kernel(self, size: int = 64) -> NDArray:
        Y, X = _grid(size)
        r2 = (X ** 2 + Y ** 2) / self.alpha ** 2
        k = (1.0 + r2) ** (-self.beta)
        return _normalise_kernel(k)

    @property
    def fwhm(self) -> float:
        """Full-width at half-maximum in pixels."""
        return 2.0 * self.alpha * np.sqrt(2 ** (1.0 / self.beta) - 1.0)

    def __repr__(self) -> str:
        return f"MoffatPSF(alpha={self.alpha}, beta={self.beta})"


# ---------------------------------------------------------------------------
# PSF estimation from a single bright point source
# ---------------------------------------------------------------------------

def estimate_psf(
    image: NDArray,
    source_row: int,
    source_col: int,
    crop_radius: int = 32,
    model: str = "double_gaussian",
) -> _BasePSF:
    """Estimate PSF parameters from an isolated bright point source.

    The function crops a region around the source, normalises it, and fits
    the chosen parametric model using non-linear least squares.

    Parameters
    ----------
    image:
        2-D float array of thermal intensities.
    source_row, source_col:
        Pixel coordinates of the point source (e.g., from :func:`detect_hotspots`).
    crop_radius:
        Half-size of the crop window in pixels.
    model:
        One of ``'gaussian'``, ``'double_gaussian'``, or ``'moffat'``.

    Returns
    -------
    _BasePSF
        A fitted PSF object whose ``kernel()`` method reproduces the measured
        PSF shape.

    Raises
    ------
    ValueError
        If the model name is unrecognised or the fit fails.
    """
    r0, c0 = int(source_row), int(source_col)
    H, W = image.shape[:2]

    # Crop around source
    r_lo = max(0, r0 - crop_radius)
    r_hi = min(H, r0 + crop_radius + 1)
    c_lo = max(0, c0 - crop_radius)
    c_hi = min(W, c0 + crop_radius + 1)
    crop = image[r_lo:r_hi, c_lo:c_hi].astype(np.float64)

    # Remove background (minimum value)
    crop = crop - crop.min()
    if crop.max() == 0:
        raise ValueError("Source region is flat – cannot estimate PSF")
    crop = crop / crop.max()

    cr, cc = np.array(crop.shape) // 2
    grid = np.mgrid[0 : crop.shape[0], 0 : crop.shape[1]]
    Y = grid[0] - cr
    X = grid[1] - cc
    r_flat = np.hypot(X, Y).ravel()
    z_flat = crop.ravel()

    # Sort by radius for robustness
    order = np.argsort(r_flat)
    r_flat, z_flat = r_flat[order], z_flat[order]

    def _gauss(r, sigma):
        return np.exp(-(r ** 2) / (2 * sigma ** 2))

    def _double_gauss(r, sigma_core, sigma_halo, alpha):
        alpha = np.clip(alpha, 0.0, 0.99)
        return (1 - alpha) * np.exp(-(r ** 2) / (2 * sigma_core ** 2)) + alpha * np.exp(
            -(r ** 2) / (2 * sigma_halo ** 2)
        )

    def _moffat(r, a, beta):
        return (1 + (r / a) ** 2) ** (-beta)

    model = model.lower()
    if model == "gaussian":
        p0 = [2.0]
        bounds = ([0.1], [crop_radius])
        popt, _ = curve_fit(_gauss, r_flat, z_flat, p0=p0, bounds=bounds, maxfev=5000)
        return GaussianPSF(sigma=float(popt[0]))

    if model == "double_gaussian":
        p0 = [1.5, 6.0, 0.15]
        bounds = ([0.1, 0.5, 0.0], [crop_radius / 2, crop_radius, 0.99])
        popt, _ = curve_fit(
            _double_gauss, r_flat, z_flat, p0=p0, bounds=bounds, maxfev=10000
        )
        return DoubleGaussianPSF(
            sigma_core=float(popt[0]),
            sigma_halo=float(popt[1]),
            halo_fraction=float(popt[2]),
        )

    if model == "moffat":
        p0 = [3.0, 2.5]
        bounds = ([0.1, 0.5], [crop_radius, 20.0])
        popt, _ = curve_fit(_moffat, r_flat, z_flat, p0=p0, bounds=bounds, maxfev=5000)
        return MoffatPSF(alpha=float(popt[0]), beta=float(popt[1]))

    raise ValueError(f"Unknown PSF model: '{model}'. Choose 'gaussian', 'double_gaussian', or 'moffat'.")
