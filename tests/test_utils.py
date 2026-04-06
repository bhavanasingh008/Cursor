"""Tests for thermal_halo.utils module."""

import numpy as np
import pytest
import tempfile
from pathlib import Path

from thermal_halo.utils import normalise, save_thermal_image, load_thermal_image


class TestNormalise:
    def test_output_range(self):
        arr = np.array([[0.0, 50.0], [100.0, 200.0]])
        result = normalise(arr, out_min=0.0, out_max=1.0)
        assert result.min() >= 0.0
        assert result.max() <= 1.0

    def test_custom_output_range(self):
        arr = np.linspace(0, 100, 100)
        result = normalise(arr, out_min=-1.0, out_max=1.0)
        assert abs(result.min() - (-1.0)) < 1e-10
        assert abs(result.max() - 1.0) < 1e-10

    def test_flat_array_returns_out_min(self):
        arr = np.ones((10, 10)) * 42.0
        result = normalise(arr, out_min=0.0, out_max=1.0)
        assert np.all(result == 0.0)

    def test_percentile_clipping(self):
        arr = np.zeros((100,))
        arr[0] = -1000.0  # outlier low
        arr[-1] = 1000.0  # outlier high
        arr[1:-1] = np.linspace(0, 10, 98)
        result = normalise(arr, out_min=0.0, out_max=1.0, percentile_lo=1, percentile_hi=99)
        # The result is clipped, so there should be many 0s and 1s
        assert result.min() == 0.0
        assert result.max() == 1.0

    def test_output_dtype_is_float64(self):
        arr = np.arange(10, dtype=np.int32)
        result = normalise(arr)
        assert result.dtype == np.float64


class TestSaveLoadImage:
    def test_roundtrip_uint8(self):
        arr = np.random.default_rng(0).uniform(0, 255, (64, 64))
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            path = Path(f.name)
        try:
            save_thermal_image(arr, path, normalise_to_uint8=True)
            loaded = load_thermal_image(path)
            # Loaded values should be in [0, 255]
            assert loaded.min() >= 0
            assert loaded.max() <= 255
            assert loaded.shape == (64, 64)
        finally:
            path.unlink(missing_ok=True)

    def test_load_multichannel(self):
        """A 3-channel image should be collapsed to 2-D."""
        from PIL import Image as PILImage
        import tempfile

        arr = np.random.default_rng(1).integers(0, 255, (32, 32, 3), dtype=np.uint8)
        pil_img = PILImage.fromarray(arr, mode="RGB")
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            path = Path(f.name)
        try:
            pil_img.save(str(path))
            loaded = load_thermal_image(path)
            assert loaded.ndim == 2
            assert loaded.shape == (32, 32)
        finally:
            path.unlink(missing_ok=True)
