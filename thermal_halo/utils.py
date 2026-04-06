"""
Utility functions for loading, saving, normalising, and visualising thermal
images.

This module is intentionally kept lightweight so that the library core does
not depend on Matplotlib (which may not be available in headless environments).
Matplotlib is imported lazily inside :func:`apply_colormap`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------

def load_thermal_image(path: str | Path) -> NDArray:
    """Load a thermal image from disk and return it as a float64 array.

    Supported formats depend on the installed PIL/Pillow build.  For 16-bit
    TIFF files (common for radiometric thermal cameras), Pillow returns the
    raw ADC counts which this function converts to float64.

    Parameters
    ----------
    path:
        Path to the image file.

    Returns
    -------
    NDArray
        2-D float64 array.  For multi-channel images the mean across channels
        is returned.
    """
    from PIL import Image  # lazy import

    img = Image.open(str(path))
    arr = np.asarray(img, dtype=np.float64)

    if arr.ndim == 3:
        # Collapse colour channels (thermal images are grayscale by nature)
        arr = arr.mean(axis=2)

    return arr


def save_thermal_image(
    image: NDArray,
    path: str | Path,
    normalise_to_uint8: bool = True,
) -> None:
    """Save a thermal image to disk.

    Parameters
    ----------
    image:
        2-D float array.
    path:
        Destination path.  The format is inferred from the extension.
    normalise_to_uint8:
        If True (default), the image is min-max normalised to [0, 255] and
        saved as an 8-bit grayscale PNG.  If False, the raw float values are
        saved as a 32-bit floating-point TIFF (requires Pillow with TIFF
        support).
    """
    from PIL import Image  # lazy import

    arr = np.asarray(image, dtype=np.float64)

    if normalise_to_uint8:
        arr_n = normalise(arr, out_min=0.0, out_max=255.0)
        pil_img = Image.fromarray(arr_n.astype(np.uint8), mode="L")
    else:
        pil_img = Image.fromarray(arr.astype(np.float32), mode="F")

    pil_img.save(str(path))


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------

def normalise(
    image: NDArray,
    out_min: float = 0.0,
    out_max: float = 1.0,
    percentile_lo: float = 0.0,
    percentile_hi: float = 100.0,
) -> NDArray:
    """Min-max normalise *image* to [out_min, out_max].

    Parameters
    ----------
    image:
        Input array (any dtype).
    out_min, out_max:
        Output range.
    percentile_lo, percentile_hi:
        Percentiles used to compute the min/max scaling values.  Using
        e.g. ``(1, 99)`` clips outliers before normalisation, useful when
        the image contains a very hot spot that would otherwise compress
        most of the dynamic range.

    Returns
    -------
    NDArray
        Float64 array normalised to [out_min, out_max].
    """
    arr = np.asarray(image, dtype=np.float64)
    lo = float(np.percentile(arr, percentile_lo))
    hi = float(np.percentile(arr, percentile_hi))

    if hi == lo:
        return np.full_like(arr, out_min)

    arr_clipped = np.clip(arr, lo, hi)
    arr_norm = (arr_clipped - lo) / (hi - lo)
    return arr_norm * (out_max - out_min) + out_min


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------

def apply_colormap(
    image: NDArray,
    cmap: str = "inferno",
) -> NDArray:
    """Apply a matplotlib colormap to a 2-D float image.

    Parameters
    ----------
    image:
        2-D array with values in any range (normalised internally to [0, 1]).
    cmap:
        Matplotlib colormap name.  Common choices for thermal imagery:
        ``'inferno'``, ``'hot'``, ``'plasma'``, ``'gray'``.

    Returns
    -------
    NDArray
        RGBA uint8 array with shape *(H, W, 4)*.
    """
    import matplotlib.pyplot as plt  # lazy import

    arr = normalise(image, 0.0, 1.0)
    cmap_fn = plt.get_cmap(cmap)
    rgba = cmap_fn(arr)  # shape (H, W, 4), values in [0, 1]
    return (rgba * 255).astype(np.uint8)


def plot_comparison(
    original: NDArray,
    corrected: NDArray,
    title_original: str = "Original",
    title_corrected: str = "Halo Removed",
    cmap: str = "inferno",
    save_path: str | Path | None = None,
) -> None:
    """Plot original vs. halo-corrected images side by side.

    Parameters
    ----------
    original:
        Original thermal image.
    corrected:
        Halo-corrected image.
    title_original, title_corrected:
        Sub-plot titles.
    cmap:
        Matplotlib colormap.
    save_path:
        If provided, the figure is saved to this path instead of being shown.
    """
    import matplotlib.pyplot as plt  # lazy import

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    vmin = min(np.percentile(original, 1), np.percentile(corrected, 1))
    vmax = max(np.percentile(original, 99), np.percentile(corrected, 99))

    axes[0].imshow(original, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    axes[0].set_title(title_original)
    axes[0].axis("off")

    im = axes[1].imshow(corrected, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    axes[1].set_title(title_corrected)
    axes[1].axis("off")

    fig.colorbar(im, ax=axes, shrink=0.8, label="Intensity")
    fig.tight_layout()

    if save_path is not None:
        fig.savefig(str(save_path), dpi=150, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()
