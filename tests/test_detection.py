"""Tests for thermal_halo.detection module."""

import numpy as np
import pytest
from thermal_halo.detection import detect_hotspots, HotSpot, _merge_nearby


def make_image_with_hotspots(
    shape=(128, 128),
    sources=None,
    background=100.0,
    noise_std=2.0,
    rng_seed=0,
):
    """Create a synthetic thermal image with Gaussian hot-spots."""
    rng = np.random.default_rng(rng_seed)
    img = rng.normal(background, noise_std, shape)

    if sources is None:
        sources = [{"row": 64, "col": 64, "amplitude": 500, "sigma": 3}]

    for src in sources:
        r, c, amp, sigma = src["row"], src["col"], src["amplitude"], src["sigma"]
        Y, X = np.ogrid[: shape[0], : shape[1]]
        gauss = amp * np.exp(-((Y - r) ** 2 + (X - c) ** 2) / (2 * sigma ** 2))
        img += gauss

    return img


class TestDetectHotspots:
    def test_detects_single_hotspot(self):
        img = make_image_with_hotspots()
        spots = detect_hotspots(img)
        assert len(spots) >= 1
        # The centroid should be near (64, 64)
        closest = min(spots, key=lambda h: (h.row - 64) ** 2 + (h.col - 64) ** 2)
        assert abs(closest.row - 64) < 5
        assert abs(closest.col - 64) < 5

    def test_detects_multiple_hotspots(self):
        sources = [
            {"row": 30, "col": 30, "amplitude": 400, "sigma": 3},
            {"row": 80, "col": 90, "amplitude": 600, "sigma": 3},
        ]
        img = make_image_with_hotspots(sources=sources)
        spots = detect_hotspots(img)
        assert len(spots) >= 2

    def test_sorted_by_descending_peak(self):
        sources = [
            {"row": 30, "col": 30, "amplitude": 200, "sigma": 2},
            {"row": 80, "col": 80, "amplitude": 800, "sigma": 2},
        ]
        img = make_image_with_hotspots(sources=sources)
        spots = detect_hotspots(img)
        if len(spots) >= 2:
            assert spots[0].peak >= spots[1].peak

    def test_returns_empty_for_flat_image(self):
        img = np.ones((64, 64)) * 100.0
        spots = detect_hotspots(img)
        assert spots == []

    def test_explicit_threshold(self):
        img = make_image_with_hotspots(background=50.0, noise_std=1.0)
        spots_high = detect_hotspots(img, threshold=400.0)
        spots_low = detect_hotspots(img, threshold=50.0)
        # Lower threshold should find at least as many spots
        assert len(spots_low) >= len(spots_high)

    def test_min_area_filter(self):
        img = make_image_with_hotspots()
        spots_all = detect_hotspots(img, min_area=1)
        spots_filtered = detect_hotspots(img, min_area=1000)
        assert len(spots_all) >= len(spots_filtered)

    def test_max_area_filter(self):
        img = make_image_with_hotspots()
        spots_all = detect_hotspots(img, max_area=None)
        spots_filtered = detect_hotspots(img, max_area=1)
        assert len(spots_all) >= len(spots_filtered)

    def test_hotspot_has_valid_bbox(self):
        img = make_image_with_hotspots()
        spots = detect_hotspots(img)
        for hs in spots:
            r0, c0, r1, c1 = hs.bbox
            assert r0 <= r1
            assert c0 <= c1
            assert r0 >= 0 and c0 >= 0
            assert r1 < img.shape[0] and c1 < img.shape[1]

    def test_invalid_image_shape(self):
        img = np.ones((4, 4, 3))
        with pytest.raises(ValueError):
            detect_hotspots(img)

    def test_merge_radius(self):
        """Two very close hot-spots should merge when merge_radius is large."""
        sources = [
            {"row": 60, "col": 60, "amplitude": 500, "sigma": 2},
            {"row": 64, "col": 64, "amplitude": 400, "sigma": 2},
        ]
        img = make_image_with_hotspots(sources=sources)
        spots_no_merge = detect_hotspots(img, merge_radius=0)
        spots_merged = detect_hotspots(img, merge_radius=20)
        assert len(spots_merged) <= len(spots_no_merge)

    def test_hotspot_repr(self):
        hs = HotSpot(row=10.5, col=20.3, peak=300.0, area=5)
        assert "HotSpot" in repr(hs)


class TestMergeNearby:
    def test_merges_close_spots(self):
        spots = [
            HotSpot(row=0, col=0, peak=100, area=1),
            HotSpot(row=1, col=1, peak=50, area=1),  # within radius 5
        ]
        merged = _merge_nearby(spots, radius=5.0)
        assert len(merged) == 1
        assert merged[0].peak == 100  # brighter spot kept

    def test_keeps_distant_spots(self):
        spots = [
            HotSpot(row=0, col=0, peak=100, area=1),
            HotSpot(row=100, col=100, peak=80, area=1),
        ]
        merged = _merge_nearby(spots, radius=5.0)
        assert len(merged) == 2
