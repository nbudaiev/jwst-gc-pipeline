# Native detector PSF trials on o135

This experiment uses the six program 10678 o135 dithers on NRCB4 in F212N and NRCBLONG in F480M. It tests a local alternative subtraction against the released m7 residual at the same mosaic pixels. It requires Python with NumPy, SciPy, Astropy, Matplotlib and drizzle. The JWST pipeline environment supplies these dependencies.

Run once per filter with its released science and m7 residual mosaics. Give each filter a separate work directory.

```sh
python scripts/analysis/bright_core_trials/detector_ramps/run.py \
  --filter F212N --science /data/o135/f212n_science_i2d.fits \
  --m7 /data/o135/f212n_m7_residual_i2d.fits \
  --work-dir /data/trial/F212N --fetch \
  --epsf /data/epsfs/epsf_core_nrcb4_f212n.fits
```

For F480M use its two mosaics and `epsf_core_nrcb5_f480m.fits`. The empirical grids used here are from [JWST-GC/epsfs, revision 7a09209](https://github.com/JWST-GC/epsfs/tree/7a09209bc0008e39c31577b855fbab1ac6d151c6). An already populated cache also works. The fetcher attempts the pinned ePSF URL if the cache lacks the file. Users with access to a protected ePSF checkout can pass the local FITS path. The fetcher downloads the twelve CAL and UNCAL inputs per filter, their named CRDS references and the contiguous byte range containing both complete RATEINTS SCI planes. A RATEINTS prefix is a partial FITS file and is read only through the end of SCI. The fetcher checks range headers, transfer sizes and FITS boundaries before accepting cached products. Interrupted pipeline stages can resume via `--from-step`.

## Measurements

The reference source list comes from local maxima on the first native dither, sampled by peak brightness with a fixed random seed. Sources with a detected neighbour exceeding 18% of their peak inside 9 native pixels are excluded. Additional selection requires coverage by at least four dithers and sufficient finite central pixels. The complete-context analysis retains only stars whose contributing input identifiers match the released context at the mosaic peak. The sample consequently excludes many crowded and heavily saturated sources. The single-dither selection can miss unresolved companions.

The reference PSF uses the local node interpolation of the published detector ePSF. Flux, centroid and a background plane are fitted on each native exposure. A ten-term tapered Gaussian-Hermite basis describes compact departures from the reference PSF. Each term has zero integrated flux. Coefficients for the field-calibrated PSF come from the 30 nearest other-star measurements in detector position, log peak and subpixel phase. No exposure of the test star supplies its own field coefficients. A separate experiment allows a free per-star shape.

The independent test trains on one official MAST RATEINTS integration and scores the other, then swaps them. Flat-field division and the native PHOTMJSR recover surface brightness. A second route fits the official combined CAL image. Both restore fitted sky planes before square-kernel, unit-pixfrac drizzle with exposure-time weights. Input WCS uses the release HDRTAB linear terms with the native SIP distortion. The pre-roll mosaic header in ROLLWBAK gives the actual drizzle grid when present. The raw-science reconstruction is checked separately from the model. The primary reported residual subtracts the drizzled native model from the **original released science pixels**. Every variant uses the same center and robust sky plane at 8–10 mosaic pixels. Core RMS uses radius ≤3 pixels, and the ring spans radii >3 through 7 pixels. The drizzled half-difference of integrations estimates random noise; common calibration errors do not appear in it.

A secondary-source trial requires a positive peak in each of two disjoint dither stacks, with centroids agreeing within 1.25 pixels. It initializes each dither's secondary position from the opposite stack and fits two positive fluxes. Integration swaps independently test both the primary and secondary fit. The separate blend trial learns one convex mixture coefficient from other spatial folds, using the original residual strength relative to the noise floor, brightness and raw saturation. Its replacement tapers between radii 3 and 4 pixels.

## Outputs

- `official_m7_projection.csv` contains per-star m7, fixed, field-calibrated and held-out RMS; coverage and raw science closure. The `same_sci_*` columns compare models on the original released SCI.
- `official_shape_validation.csv` records the integration swaps, and `drizzled_companions.csv` records differential injected-source throughput.
- `companion_scene.csv` and `blend.csv` contain repeatable secondary-peak fits and the separate spatially held-out blending test.
- `bright_gallery.png` shows the worst, quartiles, median and best gain at a matched residual stretch in each row. `marked_release.png` shows the marked F212N star. `blend_failures.png` shows the three worst initial F480M regressions and their two-source fits.
