"""Tests for thermal_halo.psf module."""

import numpy as np
import pytest
from thermal_halo.psf import (
    GaussianPSF,
    DoubleGaussianPSF,
    MoffatPSF,
    estimate_psf,
    _grid,
    _normalise_kernel,
)


class TestGaussianPSF:
    def test_kernel_sums_to_one(self):
        psf = GaussianPSF(sigma=2.0)
        k = psf.kernel(size=32)
        assert abs(k.sum() - 1.0) < 1e-10

    def test_kernel_shape(self):
        psf = GaussianPSF(sigma=3.0)
        k = psf.kernel(size=50)
        assert k.shape == (50, 50)

    def test_kernel_symmetric(self):
        psf = GaussianPSF(sigma=2.5)
        # Transpose symmetry holds for any size
        k_even = psf.kernel(size=32)
        assert np.allclose(k_even, k_even.T)
        # Flip symmetry requires odd size so the centre pixel is truly central
        k_odd = psf.kernel(size=31)
        assert np.allclose(k_odd, k_odd[::-1, :])
        assert np.allclose(k_odd, k_odd[:, ::-1])

    def test_peak_at_centre(self):
        psf = GaussianPSF(sigma=2.0)
        k = psf.kernel(size=31)
        centre = (15, 15)
        assert k[centre] == k.max()

    def test_wider_sigma_gives_flatter_peak(self):
        k_narrow = GaussianPSF(sigma=1.0).kernel(size=32)
        k_wide = GaussianPSF(sigma=5.0).kernel(size=32)
        assert k_narrow.max() > k_wide.max()

    def test_invalid_sigma(self):
        with pytest.raises(ValueError):
            GaussianPSF(sigma=0)
        with pytest.raises(ValueError):
            GaussianPSF(sigma=-1)

    def test_kernel_fft_shape(self):
        psf = GaussianPSF(sigma=2.0)
        shape = (64, 64)
        H = psf.kernel_fft(shape)
        assert H.shape == shape

    def test_repr(self):
        assert "GaussianPSF" in repr(GaussianPSF(sigma=2.0))


class TestDoubleGaussianPSF:
    def test_kernel_sums_to_one(self):
        psf = DoubleGaussianPSF()
        k = psf.kernel(size=64)
        assert abs(k.sum() - 1.0) < 1e-10

    def test_kernel_shape(self):
        psf = DoubleGaussianPSF()
        k = psf.kernel(size=48)
        assert k.shape == (48, 48)

    def test_kernel_symmetric(self):
        psf = DoubleGaussianPSF(sigma_core=1.5, sigma_halo=8.0, halo_fraction=0.2)
        k = psf.kernel(size=64)
        assert np.allclose(k, k.T)

    def test_higher_halo_fraction_gives_broader_kernel(self):
        """Increasing halo_fraction should increase the variance of the kernel."""
        k_low = DoubleGaussianPSF(halo_fraction=0.05).kernel(size=64)
        k_high = DoubleGaussianPSF(halo_fraction=0.40).kernel(size=64)
        H, W = k_low.shape
        Y, X = np.mgrid[:H, :W] - H // 2
        r2 = X ** 2 + Y ** 2
        var_low = (r2 * k_low).sum()
        var_high = (r2 * k_high).sum()
        assert var_high > var_low

    def test_invalid_params(self):
        with pytest.raises(ValueError):
            DoubleGaussianPSF(sigma_core=-1)
        with pytest.raises(ValueError):
            DoubleGaussianPSF(halo_fraction=1.0)
        with pytest.raises(ValueError):
            DoubleGaussianPSF(halo_fraction=-0.1)

    def test_zero_halo_fraction_equals_gaussian(self):
        dg = DoubleGaussianPSF(sigma_core=2.0, sigma_halo=10.0, halo_fraction=0.0)
        g = GaussianPSF(sigma=2.0)
        k_dg = dg.kernel(size=32)
        k_g = g.kernel(size=32)
        assert np.allclose(k_dg, k_g, atol=1e-12)

    def test_repr(self):
        assert "DoubleGaussianPSF" in repr(DoubleGaussianPSF())


class TestMoffatPSF:
    def test_kernel_sums_to_one(self):
        psf = MoffatPSF(alpha=3.0, beta=2.5)
        k = psf.kernel(size=64)
        assert abs(k.sum() - 1.0) < 1e-10

    def test_kernel_symmetric(self):
        psf = MoffatPSF()
        k = psf.kernel(size=64)
        assert np.allclose(k, k.T)

    def test_fwhm_formula(self):
        psf = MoffatPSF(alpha=4.0, beta=2.0)
        fwhm = psf.fwhm
        # At r = FWHM/2, PSF should be ~0.5 of its peak
        r = fwhm / 2
        ratio = (1.0 + (r / psf.alpha) ** 2) ** (-psf.beta)
        assert abs(ratio - 0.5) < 0.01

    def test_higher_beta_gives_narrower_wings(self):
        k_low = MoffatPSF(alpha=3.0, beta=1.5).kernel(size=64)
        k_high = MoffatPSF(alpha=3.0, beta=5.0).kernel(size=64)
        # Peak of high-beta should be higher (more concentrated)
        assert k_high.max() > k_low.max()

    def test_invalid_params(self):
        with pytest.raises(ValueError):
            MoffatPSF(alpha=-1.0)
        with pytest.raises(ValueError):
            MoffatPSF(beta=0.3)

    def test_repr(self):
        assert "MoffatPSF" in repr(MoffatPSF())


class TestEstimatePSF:
    def _make_synthetic_psf_image(self, psf, size=128, source_row=64, source_col=64):
        """Create a synthetic image with a single point source blurred by psf."""
        point = np.zeros((size, size))
        point[source_row, source_col] = 1000.0
        kernel = psf.kernel(size=64)
        from scipy.signal import fftconvolve
        blurred = fftconvolve(point, kernel, mode="same")
        noise = np.random.default_rng(42).normal(0, 0.01, blurred.shape)
        return blurred + noise

    def test_gaussian_estimate_recovers_sigma(self):
        true_psf = GaussianPSF(sigma=3.0)
        img = self._make_synthetic_psf_image(true_psf)
        est = estimate_psf(img, 64, 64, crop_radius=30, model="gaussian")
        assert isinstance(est, GaussianPSF)
        assert abs(est.sigma - 3.0) < 1.0  # within 1 pixel

    def test_double_gaussian_estimate(self):
        true_psf = DoubleGaussianPSF(sigma_core=2.0, sigma_halo=10.0, halo_fraction=0.2)
        img = self._make_synthetic_psf_image(true_psf)
        est = estimate_psf(img, 64, 64, crop_radius=30, model="double_gaussian")
        assert isinstance(est, DoubleGaussianPSF)

    def test_moffat_estimate(self):
        true_psf = MoffatPSF(alpha=4.0, beta=2.5)
        img = self._make_synthetic_psf_image(true_psf)
        est = estimate_psf(img, 64, 64, crop_radius=30, model="moffat")
        assert isinstance(est, MoffatPSF)

    def test_unknown_model_raises(self):
        img = np.ones((64, 64))
        img[32, 32] = 10.0
        with pytest.raises(ValueError, match="Unknown PSF model"):
            estimate_psf(img, 32, 32, model="bogus")

    def test_flat_region_raises(self):
        img = np.ones((64, 64))
        with pytest.raises(ValueError, match="flat"):
            estimate_psf(img, 32, 32)
