"""
Lens halo removal algorithms for thermal camera images.

Three complementary algorithms are provided:

1. **PSF subtraction** (:func:`remove_halo_psf_subtraction`)
   Explicitly models the halo as the convolution of the detected hot-spots
   with the lens PSF and subtracts the estimated halo image from the
   original.  This is the most physically motivated approach when the PSF is
   known or can be estimated.

2. **Morphological background estimation**
   (:func:`remove_halo_morphological`)
   Uses morphological opening (erosion followed by dilation) with a large
   structuring element to estimate the spatially smooth halo background.
   The halo estimate is subtracted from the original.  No PSF knowledge is
   needed; the method is fast but less precise near the hot-spot core.

3. **Wiener deconvolution** (:func:`remove_halo_wiener`)
   Applies Wiener filtering in the frequency domain to invert the blurring
   caused by the PSF and recover a sharper, halo-reduced image.  Works best
   when the PSF is well characterised and the noise level is known.

4. **Combined pipeline** (:func:`remove_halo_combined`)
   Applies all three methods in sequence and blends their outputs, providing
   robustness against inaccurate PSF estimates.

All functions accept and return 2-D float64 NumPy arrays.  Values are
not clipped or normalised – caller is responsible for range management.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import grey_opening, uniform_filter, gaussian_filter
from scipy.signal import fftconvolve

from .psf import _BasePSF, DoubleGaussianPSF
from .detection import HotSpot


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _ensure_2d_float(image: NDArray) -> NDArray:
    img = np.asarray(image, dtype=np.float64)
    if img.ndim != 2:
        raise ValueError("image must be a 2-D array")
    return img


def _build_halo_image(
    image_shape: tuple[int, int],
    hotspots: list[HotSpot],
    psf: _BasePSF,
    psf_kernel_size: int,
    background: float = 0.0,
) -> NDArray:
    """Build a synthetic halo image for all hot-spots.

    The detected peak of a hot-spot in the blurred image equals the true
    point-source amplitude multiplied by the PSF peak value (since the kernel
    sums to 1).  To recover the original amplitude we divide by the PSF peak
    before convolving, yielding the correct halo estimate to subtract.
    """
    kernel = psf.kernel(size=psf_kernel_size)
    psf_peak = float(kernel.max())

    point_sources = np.zeros(image_shape, dtype=np.float64)
    for hs in hotspots:
        r, c = int(round(hs.row)), int(round(hs.col))
        if 0 <= r < image_shape[0] and 0 <= c < image_shape[1]:
            # Recover the un-blurred point-source amplitude
            source_amplitude = (hs.peak - background) / max(psf_peak, 1e-12)
            point_sources[r, c] += source_amplitude

    halo = fftconvolve(point_sources, kernel, mode="same")
    return halo


def _soft_clip(image: NDArray, lo: float, hi: float) -> NDArray:
    """Smoothly clip values using a hyperbolic tangent transition at the edges."""
    return np.clip(image, lo, hi)


# ---------------------------------------------------------------------------
# Algorithm 1: PSF subtraction
# ---------------------------------------------------------------------------

def remove_halo_psf_subtraction(
    image: NDArray,
    hotspots: list[HotSpot],
    psf: _BasePSF | None = None,
    psf_kernel_size: int = 64,
    halo_scale: float = 1.0,
    preserve_source: bool = True,
    source_protect_radius: float = 5.0,
) -> NDArray:
    """Remove halos by explicit PSF subtraction.

    The algorithm:

    1. Estimate the background level from the image corners.
    2. For each detected hot-spot, model the halo as the PSF convolved with
       a point source of matching intensity.
    3. Subtract the halo estimate from the original, optionally protecting
       the hot-spot core from being erased.

    Parameters
    ----------
    image:
        Input 2-D thermal image (float).
    hotspots:
        List of :class:`~thermal_halo.detection.HotSpot` objects.  Obtain
        these from :func:`~thermal_halo.detection.detect_hotspots`.
    psf:
        PSF model to use.  If *None*, a default
        :class:`~thermal_halo.psf.DoubleGaussianPSF` is used.
    psf_kernel_size:
        Size of the PSF kernel in pixels.  Should be at least 4× the PSF
        sigma_halo to capture the full halo.
    halo_scale:
        Multiplicative scaling applied to the halo estimate before
        subtraction.  Values slightly below 1 (e.g. 0.9) reduce
        over-subtraction artefacts.
    preserve_source:
        If True, the pixels within *source_protect_radius* of each hot-spot
        centroid are kept unchanged (the halo subtraction is tapered to zero
        at the source core).
    source_protect_radius:
        Radius in pixels of the source protection zone.

    Returns
    -------
    NDArray
        Halo-corrected image.
    """
    img = _ensure_2d_float(image)

    if not hotspots:
        return img.copy()

    if psf is None:
        psf = DoubleGaussianPSF(sigma_core=1.5, sigma_halo=8.0, halo_fraction=0.15)

    # Estimate background from image corners (5% of min dimension)
    corner_r = max(1, img.shape[0] // 20)
    corner_c = max(1, img.shape[1] // 20)
    corners = np.concatenate([
        img[:corner_r, :corner_c].ravel(),
        img[:corner_r, -corner_c:].ravel(),
        img[-corner_r:, :corner_c].ravel(),
        img[-corner_r:, -corner_c:].ravel(),
    ])
    background = float(np.median(corners))

    # Build halo estimate
    halo = _build_halo_image(img.shape, hotspots, psf, psf_kernel_size, background)

    # Build source-protection mask
    correction = halo_scale * halo
    if preserve_source and source_protect_radius > 0:
        rows, cols = np.ogrid[:img.shape[0], :img.shape[1]]
        protect = np.zeros(img.shape, dtype=np.float64)
        for hs in hotspots:
            dist2 = (rows - hs.row) ** 2 + (cols - hs.col) ** 2
            protect = np.maximum(protect, np.exp(-dist2 / (2 * source_protect_radius ** 2)))
        # Taper correction to zero near each source
        correction = correction * (1.0 - protect)

    result = img - correction
    return result


# ---------------------------------------------------------------------------
# Algorithm 2: Morphological background estimation
# ---------------------------------------------------------------------------

def remove_halo_morphological(
    image: NDArray,
    opening_radius: int = 15,
    smoothing_sigma: float = 3.0,
    scale: float = 1.0,
    iterations: int = 1,
) -> NDArray:
    """Remove halos using morphological background estimation.

    Grey-scale morphological opening (erosion + dilation) with a disk-shaped
    structuring element estimates the slowly-varying halo background, which
    is then subtracted from the image.

    Unlike PSF subtraction, this method requires no PSF knowledge.  It works
    well for wide, diffuse halos but may slightly reduce the peak of extended
    sources if the structuring element is too small.

    Parameters
    ----------
    image:
        Input 2-D thermal image (float).
    opening_radius:
        Radius of the morphological structuring element in pixels.  Should
        be larger than the half-width of the point sources but smaller than
        the halo extent.  Typical value: 10–25 pixels.
    smoothing_sigma:
        Gaussian smoothing applied to the estimated background before
        subtraction, to avoid sharp artefacts from the morphological
        operation.
    scale:
        Multiplicative factor applied to the background estimate before
        subtraction.  Values < 1 prevent over-subtraction.
    iterations:
        Number of times to repeat the opening + subtraction cycle.  More
        iterations progressively reduce residual halos but risk artefacts.

    Returns
    -------
    NDArray
        Halo-corrected image.
    """
    img = _ensure_2d_float(image)

    # Build disk structuring element
    d = 2 * opening_radius + 1
    y, x = np.ogrid[-opening_radius : opening_radius + 1, -opening_radius : opening_radius + 1]
    disk = (x ** 2 + y ** 2) <= opening_radius ** 2

    result = img.copy()
    for _ in range(iterations):
        # Grey opening: erosion then dilation with disk footprint
        opened = grey_opening(result, footprint=disk)
        if smoothing_sigma > 0:
            background = gaussian_filter(opened, sigma=smoothing_sigma)
        else:
            background = opened
        result = result - scale * background

    return result


# ---------------------------------------------------------------------------
# Algorithm 3: Wiener deconvolution
# ---------------------------------------------------------------------------

def remove_halo_wiener(
    image: NDArray,
    psf: _BasePSF | None = None,
    psf_kernel_size: int = 64,
    noise_power: float | None = None,
    noise_percentile: float = 5.0,
    regularisation: float = 1e-3,
) -> NDArray:
    """Remove halos by Wiener deconvolution in the frequency domain.

    The Wiener filter is the optimal linear filter for recovering the
    original signal *f* from the blurred noisy observation::

        g = h * f + n,   f_hat = W · G

    where W = H* / (|H|² + λ) is the Wiener filter, H is the OTF, and λ
    encodes the noise-to-signal ratio.

    Parameters
    ----------
    image:
        Input 2-D thermal image (float).
    psf:
        PSF model.  If *None*, a default
        :class:`~thermal_halo.psf.DoubleGaussianPSF` is used.
    psf_kernel_size:
        Size of the PSF kernel (pixels) used to compute the OTF.
    noise_power:
        Expected noise power spectral density (scalar).  If *None*, it is
        estimated from the low-intensity percentile of the image.
    noise_percentile:
        Used when *noise_power* is None.  The noise variance is estimated as
        the variance of pixels below this percentile of the image.
    regularisation:
        Minimum value of |H|² used to avoid division by zero when the OTF
        has near-zero values.  Increase to suppress ringing artefacts at the
        cost of less aggressive deblurring.

    Returns
    -------
    NDArray
        Deconvolved (halo-reduced) image.
    """
    img = _ensure_2d_float(image)

    if psf is None:
        psf = DoubleGaussianPSF(sigma_core=1.5, sigma_halo=8.0, halo_fraction=0.15)

    # Compute OTF (zero-padded to image size)
    H = psf.kernel_fft(img.shape)

    # Estimate noise power
    if noise_power is None:
        lo_thresh = np.percentile(img, noise_percentile)
        lo_pixels = img[img <= lo_thresh]
        if lo_pixels.size > 1:
            noise_power = float(lo_pixels.var())
        else:
            noise_power = float(img.var() * 1e-4)
        noise_power = max(noise_power, 1e-12)

    # Estimate signal power
    signal_power = float(img.var())
    if signal_power == 0:
        return img.copy()

    # NSR: noise-to-signal ratio
    nsr = noise_power / signal_power

    # Wiener filter: W = H* / (|H|² + NSR)
    H_conj = np.conj(H)
    H_abs2 = np.abs(H) ** 2
    # Regularise: prevent amplification in near-zero OTF bands
    denom = np.maximum(H_abs2, regularisation) + nsr
    W = H_conj / denom

    # Apply filter in frequency domain
    G = np.fft.fft2(img)
    F_hat = W * G
    result = np.real(np.fft.ifft2(F_hat))

    return result


# ---------------------------------------------------------------------------
# Algorithm 4: Combined pipeline
# ---------------------------------------------------------------------------

def remove_halo_combined(
    image: NDArray,
    hotspots: list[HotSpot] | None = None,
    psf: _BasePSF | None = None,
    psf_kernel_size: int = 64,
    morph_opening_radius: int = 15,
    morph_smoothing_sigma: float = 3.0,
    wiener_regularisation: float = 1e-3,
    weights: tuple[float, float, float] = (0.5, 0.3, 0.2),
    detect_kwargs: dict | None = None,
) -> NDArray:
    """Remove halos using a weighted blend of all three methods.

    This is the recommended entry-point when you are unsure which algorithm
    fits your data best.  It runs PSF subtraction, morphological estimation,
    and Wiener deconvolution and blends the three results.

    Parameters
    ----------
    image:
        Input 2-D thermal image (float).
    hotspots:
        Pre-detected hot-spots.  If *None*, hot-spots are automatically
        detected using :func:`~thermal_halo.detection.detect_hotspots`.
    psf:
        PSF model.  If *None*, a default
        :class:`~thermal_halo.psf.DoubleGaussianPSF` is used.
    psf_kernel_size:
        Kernel size for PSF and Wiener computations.
    morph_opening_radius:
        Morphological structuring element radius.
    morph_smoothing_sigma:
        Gaussian smoothing sigma for morphological background.
    wiener_regularisation:
        Wiener regularisation parameter.
    weights:
        Tuple ``(w_psf, w_morph, w_wiener)`` used to blend the three
        outputs.  Weights are normalised to sum to 1.
    detect_kwargs:
        Extra keyword arguments forwarded to
        :func:`~thermal_halo.detection.detect_hotspots` when *hotspots* is
        None.

    Returns
    -------
    NDArray
        Blended halo-corrected image.
    """
    from .detection import detect_hotspots  # avoid circular import

    img = _ensure_2d_float(image)

    if psf is None:
        psf = DoubleGaussianPSF(sigma_core=1.5, sigma_halo=8.0, halo_fraction=0.15)

    if hotspots is None:
        kw = detect_kwargs or {}
        hotspots = detect_hotspots(img, **kw)

    # Run three algorithms
    result_psf = remove_halo_psf_subtraction(
        img, hotspots=hotspots, psf=psf, psf_kernel_size=psf_kernel_size
    )
    result_morph = remove_halo_morphological(
        img,
        opening_radius=morph_opening_radius,
        smoothing_sigma=morph_smoothing_sigma,
    )
    result_wiener = remove_halo_wiener(
        img, psf=psf, psf_kernel_size=psf_kernel_size,
        regularisation=wiener_regularisation,
    )

    # Normalise weights
    w = np.array(weights, dtype=np.float64)
    w = w / w.sum()

    blended = w[0] * result_psf + w[1] * result_morph + w[2] * result_wiener
    return blended
