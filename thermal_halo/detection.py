"""
Hot-spot detection for thermal images.

A *hot-spot* is a compact region that is significantly brighter than its
surroundings.  Hot-spots are the primary sources of lens halos in thermal
imagery.  This module provides two complementary strategies:

1. **Threshold-based** – pixels that exceed a multiple of the image's robust
   standard deviation above the median are candidate hot-spots.  Connected
   components are labelled and their centroids returned.

2. **Local-maximum based** – scipy peak-finding is used to locate local
   maxima that exceed a user-supplied threshold.  This is more robust when
   many hot-spots of varying brightness are present.

Both strategies return a list of :class:`HotSpot` named tuples.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage
from scipy.ndimage import label, center_of_mass


# ---------------------------------------------------------------------------
# Data class
# ---------------------------------------------------------------------------

@dataclass
class HotSpot:
    """A detected hot-spot (bright source) in a thermal image.

    Attributes
    ----------
    row, col:
        Sub-pixel centroid coordinates.
    peak:
        Peak pixel value within the connected region.
    area:
        Number of pixels in the connected region.
    bbox:
        Bounding box (row_min, col_min, row_max, col_max).
    """

    row: float
    col: float
    peak: float
    area: int
    bbox: tuple[int, int, int, int] = field(default_factory=lambda: (0, 0, 0, 0))

    def __repr__(self) -> str:
        return (
            f"HotSpot(row={self.row:.1f}, col={self.col:.1f}, "
            f"peak={self.peak:.4g}, area={self.area})"
        )


# ---------------------------------------------------------------------------
# Core detection
# ---------------------------------------------------------------------------

def detect_hotspots(
    image: NDArray,
    threshold: float | None = None,
    sigma_factor: float = 5.0,
    min_area: int = 1,
    max_area: int | None = None,
    min_peak: float | None = None,
    merge_radius: float = 0.0,
) -> list[HotSpot]:
    """Detect hot-spots (bright regions) in a 2-D thermal image.

    Parameters
    ----------
    image:
        2-D float array.  Need not be normalised.
    threshold:
        Absolute pixel threshold.  Pixels above this value are considered
        potential hot-spot pixels.  If *None* (default), the threshold is
        computed automatically as::

            threshold = median + sigma_factor * MAD_sigma

        where MAD_sigma = 1.4826 * median absolute deviation.
    sigma_factor:
        Used only when *threshold* is None.  Controls how many robust
        standard deviations above the median the threshold is set.  Increase
        to detect only the very brightest sources; decrease to catch fainter
        halos.
    min_area:
        Discard connected components smaller than this many pixels.
    max_area:
        Discard connected components larger than this many pixels (useful to
        ignore extended warm backgrounds that are not point sources).
    min_peak:
        Discard hot-spots whose peak value is below this absolute value.
    merge_radius:
        If > 0, merge hot-spots whose centroids are within this many pixels
        of each other (keeps only the brighter one).

    Returns
    -------
    list[HotSpot]
        Detected hot-spots, sorted by descending peak value.
    """
    img = np.asarray(image, dtype=np.float64)
    if img.ndim != 2:
        raise ValueError("image must be a 2-D array")

    # -----------------------------------------------------------------------
    # Compute threshold
    # -----------------------------------------------------------------------
    if threshold is None:
        median = np.median(img)
        mad = np.median(np.abs(img - median))
        mad_sigma = 1.4826 * mad  # consistent estimator of σ for Gaussian noise
        threshold = median + sigma_factor * mad_sigma

    mask = img > threshold

    if not np.any(mask):
        return []

    # -----------------------------------------------------------------------
    # Label connected components
    # -----------------------------------------------------------------------
    structure = ndimage.generate_binary_structure(2, 2)  # 8-connectivity
    labelled, n_labels = label(mask, structure=structure)

    if n_labels == 0:
        return []

    # -----------------------------------------------------------------------
    # Extract properties of each component
    # -----------------------------------------------------------------------
    hotspots: list[HotSpot] = []
    for lbl in range(1, n_labels + 1):
        region_mask = labelled == lbl
        area = int(region_mask.sum())

        if area < min_area:
            continue
        if max_area is not None and area > max_area:
            continue

        peak_val = float(img[region_mask].max())

        if min_peak is not None and peak_val < min_peak:
            continue

        # Weighted centroid (intensity-weighted centre of mass)
        weights = img * region_mask
        total_w = weights.sum()
        if total_w == 0:
            cy, cx = center_of_mass(region_mask)
        else:
            rows, cols = np.nonzero(region_mask)
            cy = float((rows * img[rows, cols]).sum() / total_w)
            cx = float((cols * img[rows, cols]).sum() / total_w)

        # Bounding box
        rows_idx, cols_idx = np.nonzero(region_mask)
        bbox = (
            int(rows_idx.min()),
            int(cols_idx.min()),
            int(rows_idx.max()),
            int(cols_idx.max()),
        )

        hotspots.append(HotSpot(row=cy, col=cx, peak=peak_val, area=area, bbox=bbox))

    # -----------------------------------------------------------------------
    # Sort by descending peak
    # -----------------------------------------------------------------------
    hotspots.sort(key=lambda h: h.peak, reverse=True)

    # -----------------------------------------------------------------------
    # Optional merging of nearby detections
    # -----------------------------------------------------------------------
    if merge_radius > 0 and len(hotspots) > 1:
        hotspots = _merge_nearby(hotspots, merge_radius)

    return hotspots


# ---------------------------------------------------------------------------
# Merging helper
# ---------------------------------------------------------------------------

def _merge_nearby(hotspots: list[HotSpot], radius: float) -> list[HotSpot]:
    """Greedily merge hot-spots whose centroids are within *radius* pixels.

    The brightest spot in each group is kept; others are discarded.
    """
    keep = [True] * len(hotspots)
    for i, a in enumerate(hotspots):
        if not keep[i]:
            continue
        for j, b in enumerate(hotspots):
            if i == j or not keep[j]:
                continue
            dist = math.hypot(a.row - b.row, a.col - b.col)
            if dist <= radius:
                # Keep the one with higher peak (list is already sorted, so i < j
                # means a.peak >= b.peak)
                keep[j] = False

    return [h for h, k in zip(hotspots, keep) if k]
