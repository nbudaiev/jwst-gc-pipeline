# Program 10678 bright-star subtraction trials

These experiments compare the original F212N and F480M m7 residual mosaics to stellar refits in o068, o118 and o135. They also test detector-frame subtraction on real exposures. The default production reduction remains available. The scripts write separate experiment products.

## Reuse an extracted F212N field

`terminal_from_m7.py` writes an additional final residual mosaic on the extraction's original JWST grid. The peer trial adjusts a bright star's native flux and position using other well-measured stars in the same exposure. It checks the existing fit in the central three pixels and skips saturated stars, close blends, and stars that already have an individualized native core.

```sh
python terminal_from_m7.py --method peer --base "$EXTRACTION" \
    --catalog "$VETTED_M7" --ledger "$M7_INPUTS_JSON" --options "$M7_LOG" \
    --reuse-rendered "$CAPTURE/manifest.json" --without-model --output "$EXTRA"
```

The capture wrapper `capture_f212n_m7.py` runs the standard extraction with `GC_F212N_CAPTURE` pointing to a fresh directory. At final cleanup it retains the native rendered residuals, fitted tables, mosaic, vetted catalog, output grid and input ledger. Keep the two original raw-fit residual and model files per detector available for checking the fitted component. The direct replay verifies the archive and PSFs, then performs one final drizzle. When a native capture is unavailable, omit `--reuse-rendered` to regenerate an ordinary render first and verify it against the archived mosaic. The offset audit gives each affected catalog row, detector exposure, multiplicative flux adjustment and angular displacement.

The alternate `--method crossdither` fits the target from other exposures. Improvements seen only in a combined mosaic can depend on alternating residual signs. Inspect individual or split-exposure residuals and nearby-source recovery alongside the final mosaic for either trial.

## Mosaics

Supply the science and hybrid m7 residual mosaics in a directory named by `MOSAICS`. Each observation and filter needs the two product suffixes `-merged_i2d.fits` and `-merged_resbgsub_hybpsf_m7_daophot_basic_mergedcat_residual_i2d.fits`. Run these commands from this directory with NumPy, SciPy, Astropy, Pillow and Matplotlib installed.

```sh
python scene_run.py --data-dir "$MOSAICS" --output "$OUT/scenes"
python scene_gallery.py "$OUT/scenes"
python scene_patches.py --data-dir "$MOSAICS" --scenes "$OUT/scenes" --out "$OUT/patches"
for band in F212N F480M; do
    python new_patches.py --data-dir "$MOSAICS" --filter "$band" --out "$OUT/independent"
done
python blind_review.py "$OUT/independent"
python population_summary.py "$OUT/independent"
```

The selection is deterministic. `scene_select.py` rebuilds the calibration and evaluation positions from the input FITS. The first cohort has 816 moderately isolated targets. The spatial validation uses eight new covered squares per observation and filter. It also includes modeled stars above the original peak ranges and stars with closer neighbors. None of its targets enters its reference library. The test omits unusable or missing cores and objects with little stellar model in the published subtraction.

The image model estimates coherent residual patterns using other stars of similar rendered shape, pixel phase and brightness. A separate set of off-axis PSFs represents light that could belong to neighbors. Only the inferred primary correction is removed. The adaptive variant scales the correction using nested pixel holdouts. Each star has separate full-fit and held-out images. A whole-central-region exclusion and differential injections probe noise interpolation and close-companion loss. See [model comparisons and validation](scene_notes.md).

Use the `ADAPT_ALL` extension for the experimental rendered image and `ADAPT_CV` for the predicted held-out pixels. The diagnostic images retain the sky. The tabulated RMS measures deviations about the same outer sky plane. `FOOTPRINT` in patch files identifies affected pixels. Gallery display scales are common to each before/after pair.

## Independent exposures

`fetch_cal.py` retrieves full public CAL files and verifies their metadata, file length and hashes. Set `GRIDS` to the detector core grid directory. The trials used NRCB2/F212N and NRCB5/F480M from the program ePSF archive at revision `7a09209`. The public B-long CAL filename uses `nrcblong`. An example for o068 follows.

```sh
python fetch_cal.py "$CAL"
python dither_population.py extract --cal "$CAL" --grid "$GRIDS/epsf_core_nrcb2_f212n.fits" --out "$OUT/native" --obs 068 --det nrcb2
python dither_population.py compare --cal "$CAL" --grid "$GRIDS/epsf_core_nrcb2_f212n.fits" --out "$OUT/native" --obs 068 --det nrcb2
python dither_blends.py --grid "$GRIDS/epsf_core_nrcb2_f212n.fits" --out "$OUT/native" --obs 068 --det nrcb2
```

Repeat for o118 and o135, then use `dither_splits.py --filter F212N --grid "$GRIDS/epsf_core_nrcb2_f212n.fits" --out "$OUT/native"`. For F480M use `nrcblong` and `epsf_core_nrcb5_f480m.fits`. These trials use finite unsaturated cores, an independent calibration-star split, and at least three measured exposures per evaluation star. Whole-dither comparisons use flux and position from other dithers tied by the calibration stars. Per-frame flux and centroid fits are a separate diagnostic. The two-source trial returns both a primary-only residual and a joint scene residual. The split-dither trial fits each native exposure independently, aligns and averages the odd/even halves, then tests whether one half predicts the other. A sky-fixed companion also repeats, so a transfer of the entire residual is unsuitable for blind star subtraction.

The pixel-phase and external catalog controls can be replayed through the original m7 builder and JWST ResampleStep using `replay_render.py --help`. The builder accepts an optional per-frame override and can write the stellar subtraction routing and flux audit. Store the experiment outputs and calibration assets outside the source tree.

## Companions and incomplete data

Use `new_patches.py --partial-stamps` with a separate output directory to evaluate sources with incomplete stamps and observable cores. The fitter excludes invalid pixels during training and scoring and preserves them in its output. Donor PSFs supply missing values only in the rendered template used for derivatives. The count of measured core pixels accompanies each result.

`color_neighbors.py --data-dir "$MOSAICS" --out "$OUT/companions"` searches the higher-resolution F212N rendering for potential neighbors of F480M sources. It compares a free neighbor amplitude at the external position with the baseline protected fit. The end-to-end differential injection gives the comparison star a different shape and an external position error with a standard deviation of 0.15 mosaic pixels per axis.

`paired_reductions.py` compares the adaptive mosaic fit, the detector model on the released science pixels, and a fixed equal-weight blend. It checks the m7 baseline numerically and scores only exactly coincident sources with complete native exposure context. See each runner's `--help` for input directories.

## Native reconstruction and independent integration checks

[Native fitting and per-pixel coverage checks](scene_native_notes.md) describes the cross-field experiment, the protected fit, and companion injections in individual exposures. [The o135 integration and ramp replay](detector_ramps/README.md) includes partial saturation, opposite-dither secondary-source detection, and integration swaps. Use `detector_ramps/export_stamps.py` to export a FITS cube with measured positions, original science, m7, alternate single-star fits, and the two-source fits.

[Cross-observation F480M PSF references](f480m_reference_library.md) describes the terminal post-processing command, paired model and residual outputs, and validation on independent detector exposures.
