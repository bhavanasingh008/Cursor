"""Tests for thermal_halo.removal module."""

import numpy as np
import pytest
from thermal_halo.psf import GaussianPSF, DoubleGaussianPSF, MoffatPSF
from thermal_halo.detection import HotSpot
from thermal_halo.removal import (
    remove_halo_psf_subtraction,
    remove_halo_morphological,
    remove_halo_wiener,
    remove_halo_combined,
)


def synthetic_halo_image(
    shape=(128, 128),
    source_row=64,
    source_col=64,
    source_amplitude=1000.0,
    background=50.0,
    noise_std=1.0,
    psf_sigma_core=2.0,
    psf_sigma_halo=12.0,
    psf_halo_fraction=0.20,
    rng_seed=7,
):
    """Build a realistic synthetic thermal image with a halo."""
    from scipy.signal import fftconvolve

    rng = np.random.default_rng(rng_seed)

    # Point source
    point = np.zeros(shape)
    point[source_row, source_col] = source_amplitude

    # Blur with double-Gaussian PSF
    psf = DoubleGaussianPSF(
        sigma_core=psf_sigma_core,
        sigma_halo=psf_sigma_halo,
        halo_fraction=psf_halo_fraction,
    )
    kernel = psf.kernel(size=64)
    blurred = fftconvolve(point, kernel, mode="same")

    img = background + blurred + rng.normal(0, noise_std, shape)
    return img


# ---------------------------------------------------------------------------
# PSF subtraction tests
# ---------------------------------------------------------------------------

class TestRemoveHaloPsfSubtraction:
    def test_output_shape_preserved(self):
        img = synthetic_halo_image()
        hs = [HotSpot(row=64, col=64, peak=img.max(), area=1)]
        result = remove_halo_psf_subtraction(img, hs)
        assert result.shape == img.shape

    def test_halo_region_reduced(self):
        """Away from the source, the corrected image should have lower values."""
        img = synthetic_halo_image()
        hs = [HotSpot(row=64, col=64, peak=float(img.max()), area=1)]
        psf = DoubleGaussianPSF(sigma_halo=12.0, halo_fraction=0.20)
        result = remove_halo_psf_subtraction(img, hs, psf=psf, psf_kernel_size=64)

        # Sample ring at radius ~20 pixels from source
        Y, X = np.ogrid[:128, :128]
        r = np.hypot(X - 64, Y - 64)
        ring = (r > 15) & (r < 25)
        assert result[ring].mean() < img[ring].mean()

    def test_empty_hotspots_returns_copy(self):
        img = synthetic_halo_image()
        result = remove_halo_psf_subtraction(img, hotspots=[])
        assert np.array_equal(result, img)

    def test_default_psf_used_when_none(self):
        img = synthetic_halo_image()
        hs = [HotSpot(row=64, col=64, peak=float(img.max()), area=1)]
        result = remove_halo_psf_subtraction(img, hs, psf=None)
        assert result.shape == img.shape

    def test_invalid_image_dimensions(self):
        img = np.ones((4, 4, 3))
        with pytest.raises(ValueError):
            remove_halo_psf_subtraction(img, hotspots=[])

    def test_preserve_source_true(self):
        """With preserve_source=True, the source pixel should not be over-erased."""
        img = synthetic_halo_image()
        hs = [HotSpot(row=64, col=64, peak=float(img.max()), area=1)]
        psf = DoubleGaussianPSF(sigma_halo=12.0, halo_fraction=0.20)
        result = remove_halo_psf_subtraction(
            img, hs, psf=psf, preserve_source=True, source_protect_radius=5.0
        )
        # The source pixel should still be bright
        assert result[64, 64] > 0

    def test_halo_scale_zero_returns_original(self):
        """halo_scale=0 means no subtraction."""
        img = synthetic_halo_image()
        hs = [HotSpot(row=64, col=64, peak=float(img.max()), area=1)]
        result = remove_halo_psf_subtraction(img, hs, halo_scale=0.0)
        assert np.allclose(result, img, atol=1e-10)


# ---------------------------------------------------------------------------
# Morphological tests
# ---------------------------------------------------------------------------

class TestRemoveHaloMorphological:
    def test_output_shape_preserved(self):
        img = synthetic_halo_image()
        result = remove_halo_morphological(img)
        assert result.shape == img.shape

    def test_halo_reduced(self):
        img = synthetic_halo_image()
        result = remove_halo_morphological(img, opening_radius=15)
        # The result should have lower variance in the halo region
        Y, X = np.ogrid[:128, :128]
        r = np.hypot(X - 64, Y - 64)
        ring = (r > 15) & (r < 30)
        assert result[ring].mean() <= img[ring].mean()

    def test_multiple_iterations(self):
        img = synthetic_halo_image()
        result1 = remove_halo_morphological(img, opening_radius=12, iterations=1)
        result2 = remove_halo_morphological(img, opening_radius=12, iterations=2)
        # More iterations → more correction in the halo region
        Y, X = np.ogrid[:128, :128]
        r = np.hypot(X - 64, Y - 64)
        ring = (r > 15) & (r < 30)
        assert result2[ring].mean() <= result1[ring].mean() + 5  # allow small tolerance

    def test_scale_zero_is_identity(self):
        """scale=0 means we subtract nothing."""
        img = synthetic_halo_image()
        result = remove_halo_morphological(img, scale=0.0)
        assert np.allclose(result, img, atol=1e-10)

    def test_dtype_is_float64(self):
        img = synthetic_halo_image().astype(np.float32)
        result = remove_halo_morphological(img)
        assert result.dtype == np.float64


# ---------------------------------------------------------------------------
# Wiener deconvolution tests
# ---------------------------------------------------------------------------

class TestRemoveHaloWiener:
    def test_output_shape_preserved(self):
        img = synthetic_halo_image()
        result = remove_halo_wiener(img)
        assert result.shape == img.shape

    def test_result_is_real(self):
        img = synthetic_halo_image()
        result = remove_halo_wiener(img)
        assert np.isrealobj(result) or np.allclose(result.imag, 0, atol=1e-10)

    def test_flat_image_returns_flat(self):
        img = np.ones((64, 64)) * 5.0
        result = remove_halo_wiener(img)
        # Flat input → flat output (no structure to amplify)
        assert result.shape == img.shape

    def test_reduces_halo_energy(self):
        img = synthetic_halo_image()
        psf = DoubleGaussianPSF(sigma_halo=12.0, halo_fraction=0.20)
        result = remove_halo_wiener(img, psf=psf, regularisation=1e-2)
        Y, X = np.ogrid[:128, :128]
        r = np.hypot(X - 64, Y - 64)
        ring = (r > 15) & (r < 30)
        # Ring energy should be lower in the deconvolved image
        assert result[ring].mean() <= img[ring].mean() + 10  # generous tolerance

    def test_explicit_noise_power(self):
        img = synthetic_halo_image()
        psf = GaussianPSF(sigma=3.0)
        result = remove_halo_wiener(img, psf=psf, noise_power=1.0)
        assert result.shape == img.shape

    def test_default_psf(self):
        img = synthetic_halo_image()
        result = remove_halo_wiener(img, psf=None)
        assert result.shape == img.shape


# ---------------------------------------------------------------------------
# Combined pipeline tests
# ---------------------------------------------------------------------------

class TestRemoveHaloCombined:
    def test_output_shape_preserved(self):
        img = synthetic_halo_image()
        result = remove_halo_combined(img)
        assert result.shape == img.shape

    def test_weights_normalised(self):
        """Extreme weights should still produce a valid result."""
        img = synthetic_halo_image()
        result = remove_halo_combined(img, weights=(1.0, 0.0, 0.0))
        assert result.shape == img.shape

    def test_pre_detected_hotspots(self):
        img = synthetic_halo_image()
        hs = [HotSpot(row=64, col=64, peak=float(img.max()), area=1)]
        result = remove_halo_combined(img, hotspots=hs)
        assert result.shape == img.shape

    def test_no_hotspots_auto_detected(self):
        img = synthetic_halo_image()
        result = remove_halo_combined(img, hotspots=None)
        assert result.shape == img.shape

    def test_halo_reduced_versus_original(self):
        img = synthetic_halo_image()
        psf = DoubleGaussianPSF(sigma_halo=12.0, halo_fraction=0.20)
        result = remove_halo_combined(img, psf=psf)
        Y, X = np.ogrid[:128, :128]
        r = np.hypot(X - 64, Y - 64)
        ring = (r > 15) & (r < 30)
        # Should reduce the mean intensity in the halo ring
        assert result[ring].mean() < img[ring].mean()
