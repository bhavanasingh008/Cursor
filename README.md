# thermal_halo – Lens Halo Removal for Thermal Cameras

A Python library that implements algorithms to detect and remove the lens halo
artefact that appears in thermal (infrared) camera imagery around bright heat
sources.

---

## Background: What Is a Lens Halo?

Thermal cameras use germanium or chalcogenide optics with an inherently wider
point-spread function (PSF) than visible-light lenses.  When a bright heat
source (flame, hot machinery, sun glint, etc.) appears in the scene, the
extended PSF wings redistribute energy outward into a diffuse glow—a *lens
halo*—around the source.  This:

* Reduces apparent contrast of nearby objects.
* Creates false temperature readings in the halo region.
* Obscures smaller warm objects close to a dominant hot source.

---

## Algorithm Overview

The library provides three complementary halo-removal algorithms and a
combined pipeline.

### 1. PSF Subtraction (`remove_halo_psf_subtraction`)

**Principle:** Model the halo as the convolution of detected point sources
with the lens PSF and subtract the result.

```
Halo_estimate = PSF ⊛ (Σ source_i × δ(r − r_i))
Corrected = Image − α × Halo_estimate
```

**Steps:**
1. Estimate the background level from image corners.
2. Detect bright point sources (hot-spots) using median + MAD thresholding.
3. Recover each source's un-blurred amplitude by dividing the observed peak
   by the PSF peak value.
4. Place scaled point sources on a blank canvas and convolve with the PSF
   kernel to produce the halo estimate.
5. Subtract the halo estimate (optionally tapered to zero near the source
   core to avoid erasing the source).

**Strengths:** Physically motivated; subtracts only the part of the image
attributable to halo spreading.  
**Limitations:** Accuracy depends on PSF knowledge; does not suppress halos
from distributed warm regions.

---

### 2. Morphological Background Estimation (`remove_halo_morphological`)

**Principle:** Grey-scale morphological opening (erosion → dilation) with a
large disk structuring element estimates the slowly-varying halo background,
which is then subtracted.

```
Background ≈ GaussianSmooth( GreyOpen(Image, disk(R)) )
Corrected  = Image − β × Background
```

**Steps:**
1. Apply grey morphological opening with a disk of radius *R* pixels.
   The structuring element must be larger than the point-source core so
   that compact bright sources are eroded away, leaving only the broad halo
   and thermal background.
2. Smooth the opened image with a Gaussian to remove morphological artefacts.
3. Subtract the smoothed background.

**Strengths:** Requires no PSF knowledge; fast; handles distributed halos.  
**Limitations:** May slightly attenuate extended warm objects; radius *R*
must be tuned to the expected halo width.

---

### 3. Wiener Deconvolution (`remove_halo_wiener`)

**Principle:** Apply the optimal Wiener filter in the frequency domain to
invert the blurring caused by the PSF:

```
W(f) = H*(f) / ( |H(f)|² + NSR )
F̂(f) = W(f) · G(f)
```

where *H* is the optical transfer function (OTF, the FFT of the PSF), *G* is
the blurred image, *NSR* = noise power / signal power is the noise-to-signal
ratio, and *F̂* is the deconvolved estimate.

**Steps:**
1. Compute the OTF by zero-padding the PSF kernel to the image size and
   taking the FFT.
2. Estimate noise power from the low-intensity percentile of the image.
3. Construct the Wiener filter with a regularisation floor to avoid
   amplifying noise at OTF zeros.
4. Multiply in frequency domain, then inverse-FFT.

**Strengths:** Optimal under Gaussian noise assumptions; sharpens the image
while suppressing noise.  
**Limitations:** Ringing artefacts appear when PSF is inaccurate or
regularisation is too low; requires a good PSF estimate.

---

### 4. Combined Pipeline (`remove_halo_combined`)

Runs all three algorithms and blends their outputs with user-supplied weights:

```
Result = w₁ × PSF_subtraction + w₂ × Morphological + w₃ × Wiener
```

This provides robustness: if one algorithm fails (e.g. wrong PSF), the others
provide a reasonable fallback.  Default weights: `(0.5, 0.3, 0.2)`.

---

## PSF Models

| Class | Formula | Parameters |
|---|---|---|
| `GaussianPSF` | G(r; σ) | `sigma` |
| `DoubleGaussianPSF` | (1−α)·G(σ_core) + α·G(σ_halo) | `sigma_core`, `sigma_halo`, `halo_fraction` |
| `MoffatPSF` | (1 + (r/α)²)^(−β) | `alpha`, `beta` |

`DoubleGaussianPSF` is the recommended default for thermal optics.
`MoffatPSF` better captures power-law wing behaviour.

PSF parameters can be estimated from an isolated bright point source using
`estimate_psf()`, which fits the chosen model to the radial profile via
non-linear least squares.

---

## Hot-Spot Detection

`detect_hotspots()` uses robust statistics (median + MAD) to find pixels
significantly brighter than the background, labels connected components, and
returns a list of `HotSpot` objects with sub-pixel centroid, peak intensity,
area, and bounding box.

Key parameters:
- `sigma_factor` – number of robust σ above median for threshold (default 5).
- `min_area` / `max_area` – area filters to exclude noise pixels or large
  extended warm regions.
- `merge_radius` – merge detections whose centroids are within this many
  pixels (keeps brighter one).

---

## Installation

```bash
pip install numpy scipy scikit-image matplotlib pillow
# Then clone this repo and add it to your path, or:
pip install -e .
```

---

## Quick Start

```python
import numpy as np
from thermal_halo import (
    detect_hotspots,
    DoubleGaussianPSF,
    remove_halo_combined,
    load_thermal_image,
    save_thermal_image,
)

# Load a 16-bit radiometric TIFF from your camera
image = load_thermal_image("scene.tiff")

# (Optional) define or estimate the PSF
psf = DoubleGaussianPSF(sigma_core=2.0, sigma_halo=10.0, halo_fraction=0.15)

# Detect hot-spots
hotspots = detect_hotspots(image, sigma_factor=5.0)
print(f"Found {len(hotspots)} hot-spots")

# Remove halos using the combined pipeline
corrected = remove_halo_combined(image, hotspots=hotspots, psf=psf)

# Save result
save_thermal_image(corrected, "corrected.png")
```

### Run the full demo

```bash
python3 examples/demo_halo_removal.py
```

This generates `examples/halo_removal_demo.png` showing original vs. all
three correction methods on a synthetic thermal scene with three hot-spots.

---

## API Reference

### `thermal_halo.psf`
- `GaussianPSF(sigma)` – single Gaussian PSF
- `DoubleGaussianPSF(sigma_core, sigma_halo, halo_fraction)` – two-component
- `MoffatPSF(alpha, beta)` – Moffat profile
- `estimate_psf(image, source_row, source_col, crop_radius, model)` – fit PSF
  to a detected point source

### `thermal_halo.detection`
- `detect_hotspots(image, threshold, sigma_factor, min_area, max_area, min_peak, merge_radius)`
- `HotSpot` – dataclass with `row`, `col`, `peak`, `area`, `bbox`

### `thermal_halo.removal`
- `remove_halo_psf_subtraction(image, hotspots, psf, psf_kernel_size, halo_scale, preserve_source, source_protect_radius)`
- `remove_halo_morphological(image, opening_radius, smoothing_sigma, scale, iterations)`
- `remove_halo_wiener(image, psf, psf_kernel_size, noise_power, noise_percentile, regularisation)`
- `remove_halo_combined(image, hotspots, psf, psf_kernel_size, morph_opening_radius, morph_smoothing_sigma, wiener_regularisation, weights, detect_kwargs)`

### `thermal_halo.utils`
- `load_thermal_image(path)` – load image as float64 2-D array
- `save_thermal_image(image, path, normalise_to_uint8)` – save to disk
- `normalise(image, out_min, out_max, percentile_lo, percentile_hi)` – min-max
- `apply_colormap(image, cmap)` – return RGBA uint8 array
- `plot_comparison(original, corrected, ...)` – side-by-side Matplotlib figure

---

## Running Tests

```bash
python3 -m pytest tests/ -v
```

69 tests covering PSF models, hot-spot detection, all three removal
algorithms, and utilities.

---

## Project Structure

```
thermal_halo/
    __init__.py      – public API
    psf.py           – PSF models and estimation
    detection.py     – hot-spot detection
    removal.py       – halo removal algorithms
    utils.py         – I/O, normalisation, visualisation
tests/
    test_psf.py
    test_detection.py
    test_removal.py
    test_utils.py
examples/
    demo_halo_removal.py   – end-to-end demo on synthetic data
```

---

## Algorithm Selection Guide

| Scenario | Recommended |
|---|---|
| Known PSF, isolated point sources | `remove_halo_psf_subtraction` |
| Unknown PSF, wide diffuse halos | `remove_halo_morphological` |
| Known PSF, want sharpened output | `remove_halo_wiener` |
| Uncertain about PSF accuracy | `remove_halo_combined` |
| Real-time / embedded | `remove_halo_morphological` (lowest compute) |

---

## Tuning Tips

- **Morphological radius**: Start with ≈ 1.5× the expected halo FWHM in
  pixels.  Too small → sources bleed into the background estimate; too large
  → slow and may remove extended warm areas.
- **Wiener regularisation**: Increase `regularisation` (e.g. `1e-2`) when
  ringing artefacts appear; decrease for more aggressive deblurring.
- **PSF halo_fraction**: Values 0.05–0.25 are typical for uncooled LWIR
  cameras; cooled MWIR cameras often have smaller halo fractions (0.03–0.10).
- **sigma_factor for detection**: Use 4–6 for images with isolated bright
  sources; use 2–3 if hot-spots are only slightly above background (but
  expect more false positives).
