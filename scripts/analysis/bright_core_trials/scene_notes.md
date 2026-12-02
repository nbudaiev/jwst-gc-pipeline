# Program 10678 bright-star scene fits

These experiments apply additive corrections to released stage-3 science and jicama m7 residual mosaics. They evaluate nine sky patches in F212N and F480M across observations 068, 118 and 135. The fixed sample has 139 F212N and 677 F480M measurements. Partial saturation can occur in this brightness range. The selection requires a finite 21×21 core stamp, an existing rendered source, local peak S/N ≥25 and moderate isolation.

## Reproduction

Supply the science and residual mosaics for each observation and filter. Their common file stem is `jw10678-o{obs}_t001_nircam_clear-{filter}-merged`, with lowercase filter and three-digit observation number. The required suffixes are `_i2d.fits` and `_resbgsub_hybpsf_m7_daophot_basic_mergedcat_residual_i2d.fits`. NumPy, SciPy, Astropy, Matplotlib and Pillow are required. Run the commands from this directory.

```sh
python scene_run.py --data-dir /path/to/mosaics --output /path/to/results
python scene_ablation.py --data-dir /path/to/mosaics --output /path/to/results
python scene_gallery.py /path/to/results
```

The sample selectors run directly on these files. To record the exact input coordinates separately, run `python scene_select.py --data-dir /path/to/mosaics --output /path/to/positions.csv`. Both numerical runners accept a `--positions` override with the same schema. Coordinates are zero-based.

## Model and validation

The model uses the actual m7 rendering, recovered as SCI minus the released residual. In each observation, it excludes all calibration centers within 64 pixels in both axes of the test target, then selects up to 150 comparison stars by rendered brightness, phase and core shape. A robust local brightness regression estimates the mean residual at each native pixel. Eight covariance eigenvectors describe the remaining inter-star variation. Additional columns represent small flux and centroid changes in the rendered target. For weighting, the fit combines the error image, local sky scatter, discarded-mode scatter and a small noise floor. F480M uses a narrower correction footprint and twice the discarded-mode scatter because broad wing fits degraded the low-contrast cores.

The joint fit includes shifted PSFs at eight angles on each of three rings around the target. These nuisance terms represent possible neighboring-source light. Only the primary-star contribution is removed. The adaptive variant estimates a scalar strength using predictions on inner held-out folds and clips it to [0, 1]. It recalculates this strength separately within each outer fold. The sky plane comes from radii 8–10 pixels and is retained in output FITS images.

The full-pixel products use every available fitting pixel. In the primary validation, each displayed pixel is predicted after withholding its 2×2-block fold. Other tests exclude the entire central 3×3 block, then the central 5×5 while scoring the same central 3×3. The rendered peak is the photometric predictor. A flat-ERR rerun tests sensitivity to per-pixel error structure. With the catalog fixed, a broader PSF from a different observation is injected at randomized angles and separations of 2, 3 and 5 pixels. Both fit variants are rerun before and after injection. Throughput measures the differential matched-template amplitude in a 2.5-pixel aperture. A tilted, extended source probes diffuse-feature distortion. Mosaic pixels share drizzle correlations. These controls leave independent detector-exposure validation as a separate measurement.


## Comparisons and output

The ablation runner independently compares flux plus centroid, a compact radial model, an empirical mean alone, cross-observation covariance models, local covariance with and without neighboring-source protection, wing-variance weighting, a free local-mean amplitude and nested acceptance thresholds.

Per-filter FITS store a metadata table plus 21×21 stamps for SCI, released M7, fitted SKY, the full-pixel PRODUCT and WITHHELD validation image. ADAPT_ALL and ADAPT_CV contain their adaptive counterparts. CENTER3 and GUARDED contain fits with progressively larger central masks. Score those two extensions only on their central 3×3 pixels. The per-star CSV includes signed fractional gains, local sky, peak, companion throughput and blank-sky controls. The HTML gallery contains both strengths for every selected star and uses one signed residual scale per star.
