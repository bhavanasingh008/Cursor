"""
Demonstration of lens halo removal on a synthetic thermal camera image.

This script:
  1. Generates a realistic synthetic thermal image with multiple hot-spots
     and visible halo artefacts.
  2. Auto-detects the hot-spots.
  3. Optionally estimates the PSF from one of the detected hot-spots.
  4. Runs all three removal algorithms individually, plus the combined
     pipeline.
  5. Saves a side-by-side comparison figure to 'halo_removal_demo.png'.

Run:
    python3 examples/demo_halo_removal.py
"""

import sys
import numpy as np
from pathlib import Path

# Make sure the package is importable from the repo root without installing
sys.path.insert(0, str(Path(__file__).parent.parent))

from scipy.signal import fftconvolve
import matplotlib

matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt

from thermal_halo.psf import DoubleGaussianPSF, estimate_psf
from thermal_halo.detection import detect_hotspots
from thermal_halo.removal import (
    remove_halo_psf_subtraction,
    remove_halo_morphological,
    remove_halo_wiener,
    remove_halo_combined,
)
from thermal_halo.utils import normalise


# ---------------------------------------------------------------------------
# 1. Synthesise a thermal scene
# ---------------------------------------------------------------------------

def make_scene(
    shape=(256, 256),
    background=50.0,
    noise_std=1.0,
    sources=None,
    psf_sigma_core=2.0,
    psf_sigma_halo=12.0,
    psf_halo_fraction=0.15,
    rng_seed=12,
):
    """Create a synthetic thermal image with halo artefacts.

    Sources have high amplitude so halos are clearly visible, while the
    background is kept low so that hot-spots can be reliably detected.
    """
    rng = np.random.default_rng(rng_seed)
    H, W = shape

    if sources is None:
        sources = [
            {"row": 80,  "col": 80,  "amplitude": 3000},
            {"row": 180, "col": 170, "amplitude": 2000},
            {"row": 60,  "col": 200, "amplitude": 1200},
        ]

    # Build point source map
    point_map = np.zeros(shape)
    for src in sources:
        point_map[src["row"], src["col"]] = src["amplitude"]

    # Convolve with PSF to produce halo
    psf = DoubleGaussianPSF(
        sigma_core=psf_sigma_core,
        sigma_halo=psf_sigma_halo,
        halo_fraction=psf_halo_fraction,
    )
    kernel = psf.kernel(size=64)
    blurred = fftconvolve(point_map, kernel, mode="same")

    img = background + blurred + rng.normal(0, noise_std, shape)
    return img, psf


# ---------------------------------------------------------------------------
# 2. Run all algorithms and plot
# ---------------------------------------------------------------------------

def main():
    print("Generating synthetic thermal scene …")
    img, true_psf = make_scene()

    # Detect hot-spots
    print("Detecting hot-spots …")
    hotspots = detect_hotspots(img, sigma_factor=5.0, max_area=50)
    print(f"  Found {len(hotspots)} hot-spot(s):")
    for hs in hotspots:
        print(f"    {hs}")

    # PSF estimation (use the brightest spot).
    # In practice the estimator works best when the hot-spot is an almost
    # pure point source.  When the cropped region also contains overlapping
    # halos from neighbours, sigma_halo may be over-estimated.  Here we
    # attempt estimation and fall back to the true PSF for a clean demo.
    if hotspots:
        bright = hotspots[0]
        print(f"\nEstimating PSF from brightest hot-spot at "
              f"({bright.row:.1f}, {bright.col:.1f}) …")
        try:
            est_psf = estimate_psf(
                img,
                source_row=int(round(bright.row)),
                source_col=int(round(bright.col)),
                crop_radius=40,
                model="double_gaussian",
            )
            print(f"  Estimated PSF: {est_psf}")
            # Sanity-check: if halo sigma is unrealistically large, fall back
            if est_psf.sigma_halo > 30:
                print("  Estimated sigma_halo implausibly large; "
                      "falling back to known PSF for demo clarity.")
                est_psf = true_psf
        except Exception as e:
            print(f"  PSF estimation failed ({e}); using true PSF.")
            est_psf = true_psf
    else:
        print("No hot-spots detected; using known PSF.")
        est_psf = true_psf
    print(f"  Using PSF: {est_psf}")

    # Run removal algorithms
    print("\nRunning PSF subtraction …")
    result_psf = remove_halo_psf_subtraction(
        img, hotspots=hotspots, psf=est_psf, psf_kernel_size=64
    )

    print("Running morphological background estimation …")
    result_morph = remove_halo_morphological(img, opening_radius=15)

    print("Running Wiener deconvolution …")
    result_wiener = remove_halo_wiener(img, psf=est_psf, psf_kernel_size=64, regularisation=5e-3)

    print("Running combined pipeline …")
    result_combined = remove_halo_combined(
        img,
        hotspots=hotspots,
        psf=est_psf,
        psf_kernel_size=64,
        morph_opening_radius=15,
        wiener_regularisation=5e-3,
        weights=(0.5, 0.3, 0.2),
    )

    # -----------------------------------------------------------------------
    # Plot
    # -----------------------------------------------------------------------
    print("\nSaving comparison figure to 'halo_removal_demo.png' …")
    cmap = "inferno"
    vmin = float(np.percentile(img, 1))
    vmax = float(np.percentile(img, 99))

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle("Thermal Camera Lens Halo Removal", fontsize=14, fontweight="bold")

    panels = [
        (img,            "Original (with halos)"),
        (result_psf,     "PSF Subtraction"),
        (result_morph,   "Morphological"),
        (result_wiener,  "Wiener Deconvolution"),
        (result_combined,"Combined (weighted blend)"),
    ]

    for ax, (data, title) in zip(axes.ravel(), panels):
        im = ax.imshow(data, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
        ax.set_title(title, fontsize=11)
        ax.axis("off")
        # Mark detected hot-spots on each panel
        for hs in hotspots:
            ax.plot(hs.col, hs.row, "cx", markersize=8, markeredgewidth=2)

    # Hide the unused 6th axis
    axes.ravel()[-1].axis("off")

    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.6, label="Radiance (ADU)")
    fig.tight_layout()
    out_path = Path(__file__).parent / "halo_removal_demo.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Done. Figure saved to: {out_path}")

    # -----------------------------------------------------------------------
    # Print quantitative reduction in halo ring intensity
    # -----------------------------------------------------------------------
    H, W = img.shape
    Y_g, X_g = np.ogrid[:H, :W]
    results_dict = {
        "PSF subtraction": result_psf,
        "Morphological": result_morph,
        "Wiener": result_wiener,
        "Combined": result_combined,
    }
    print("\nMean halo-ring intensity (radius 25–55 px around each source):")
    print(f"  {'Method':<25}  {'Mean intensity':>15}  {'Reduction':>10}")
    print("  " + "-" * 54)

    for hs in hotspots:
        r_grid = np.hypot(X_g - hs.col, Y_g - hs.row)
        ring = (r_grid >= 25) & (r_grid <= 55)
        orig_mean = float(img[ring].mean())
        print(f"\n  Hot-spot at ({hs.row:.0f}, {hs.col:.0f}), original ring mean = {orig_mean:.2f}")
        for name, res in results_dict.items():
            m = float(res[ring].mean())
            pct = 100 * (orig_mean - m) / max(abs(orig_mean), 1e-6)
            print(f"  {name:<25}  {m:>15.2f}  {pct:>9.1f}%")


if __name__ == "__main__":
    main()
