# F480M terminal corrections from independent pointings

The local F480M fit needs 12 spatially separated, uncrowded calibration stars. A small footprint can contain a bright star with a large residual and too few local calibrators. This optional post-extraction fit supplies reference stars from other observations of the same detector. It writes a separate residual mosaic, the complementary star model and a sparse record of every applied correction. It preserves the input files and source catalogs.

## Applying the correction

Run in the reduction environment. The target files must share a calibrated grid in MJy/sr. Supply the m7 vetted-catalog residual and its paired model. Each reference requires its science image and corresponding residual.

```bash
python scripts/analysis/bright_core_trials/apply_f480m_reference_library.py \
    target_data_i2d.fits target_m7_residual_i2d.fits target_m7_model_i2d.fits result \
    --reference other_field_1_data_i2d.fits other_field_1_m7_residual_i2d.fits \
    --reference other_field_2_data_i2d.fits other_field_2_m7_residual_i2d.fits
```

The result directory must be new. The tool accepts original m7 products and products with the existing local terminal correction. For locally corrected inputs, keep the existing `*_adaptive_stars.fits` sidecar alongside its residual. The tool reconstructs the pre-correction residual for fitting and adds only the new contributions to the saved model and residual. The output sidecar stores the cumulative model patches, individual trial decisions and held-out pixel scores. Positive model patches are subtracted from the residual.

External peers must share the target detector, filter, pupil, plate scale and image orientation. Grid sampling must agree to 0.1% and exposure aperture angles to 0.05°. On full-field mosaics, `CON` and `HDRTAB` identify the exposures contributing within three pixels of each target and donor. A mixed-detector or mixed-roll footprint receives no external fit. Without a context cube, all exposure rows must agree. A mosaic without a contributor table receives no external fit, even when its primary header names a detector. The target observation cannot be a reference, external peers must be more than 64 target pixels away on the sky, and repeated detections of the same sky source are counted once per detector. The method retains the existing local fit wherever there are at least 12 local peers. For other qualified targets it requires at least 12 eligible external peers and a decrease in squared core residual on four withheld pixel folds.

## Finishing the three full survey extractions

Run `python scripts/analysis/bright_core_trials/survey_f480m_reference_library.py /path/to/full_field` after campaign QA. The program requires m7 completion and verified cross-band catalogs for all six arms in program 10678 observations o068, o118 and o135. Use `--check-ready` to inspect the barrier or `--wait` to poll it. The default product directory is `survey_metrics/f480m-reference-library`. An identical repeat reuses the completed report.

Each pointing starts with its frozen native terminal m7 model, residual and vetted source catalog. It borrows only detector- and orientation-compatible reference stars from the other two candidate observations. If every eligible target has local calibration, it skips the external reference images. A field with no additional pixel change contains only audit tables. A field with a change also receives separate model and residual FITS, the sparse corrections, and a matched-stretch comparison image. Its audit gives all candidate and eligible denominators, decisions, gains against the fixed m7 and control, propagated errors, background scatter, saturation flags and neighboring fluxes. Where the same sky position was independently evaluated in a six-dither BLONG cutout, the table includes those split-dither and companion tests. The cutout and full-field results are separately labeled. Source model, residual and science paths stay read-only, and the report verifies each catalog checksum before and after the analysis.

Each affected core also receives a nearest-native-pixel quality audit under the six contributing detector GWCS transforms. Within the 29 core pixels the report counts positions with positive finite error and finite science in at least three dithers. It separately counts positions meeting that requirement after excluding SATURATED as well as DO_NOT_USE and NON_SCIENCE. The second mask yields its own before/after RMS and gain. A saturated science value can be finite where earlier ramp groups contributed. Native sky projection requires the JWST reduction environment. Absent calibrated exposures are recorded per detector.

To compare external-only fitting across more stars, add `--external-sample 64`. This separate experiment samples up to 64 bright stars per homogeneous detector footprint, using midpoint ranks along the science brightness distribution. It keeps the native catalogs and mosaics intact and writes tables and comparison figures under `survey_metrics/f480m-fixed-external-sample`. It records the complete eligible population, sampled stars, compatible references, held-out decisions, detector-quality support and changes relative to both the matched control and the native fixed m7. It evaluates 50%, 75% and 100% of the external fit on the same stars. It also tests equal-weight averaging of nonzero local and external fits, retaining the sole available fit when only one is supported. A valid reference bank can predict a zero correction under held-out validation. A detector or orientation without enough compatible peers keeps the existing native rendering.

## Checking independent dithers

The validation command fits on five exposures and applies the correction to the sixth for a six-dither observation. It also fits on alternate halves and applies to the other half. Catalog positions and fluxes stay fixed. Supply the original detector science and the corresponding per-exposure residual from rendering the final vetted catalog. Use the m7 `*_mergedcat_residual.fits` per-frame products. The archive's `*_lblmerged_residual.fits` contains a different fit. Supply one pair per exposure in chronological order.

```bash
python scripts/analysis/bright_core_trials/validate_f480m_reference_library.py \
    target_data_i2d.fits target_m7_residual_i2d.fits withheld_stars.ecsv \
    --output-wcs _mergedcat_grid_o068_f480m.asdf \
    --reference other_field_1_data_i2d.fits other_field_1_m7_residual_i2d.fits \
    --reference other_field_2_data_i2d.fits other_field_2_m7_residual_i2d.fits \
    --dither exposure1_cal.fits exposure1_m7_mergedcat_residual.fits \
    --dither exposure2_cal.fits exposure2_m7_mergedcat_residual.fits \
    --dither exposure3_cal.fits exposure3_m7_mergedcat_residual.fits \
    --dither exposure4_cal.fits exposure4_m7_mergedcat_residual.fits \
    --dither exposure5_cal.fits exposure5_m7_mergedcat_residual.fits \
    --dither exposure6_cal.fits exposure6_m7_mergedcat_residual.fits
```

Use the same CRDS context as the reduction so the single-dither drizzles use the same weighting. If the individual exposures are already drizzled onto the final grid, omit `--output-wcs` and supply the individual science and residual mosaics with their weight arrays. The command first checks that their weighted sum reproduces the archived science and pre-terminal residual. It then scores every complete bright science peak above 390 MJy/sr inside the common footprint, using a three-pixel core and a 6–9 pixel local sky. Positive gains indicate a smaller RMS.

## Program 10678 cutout validation

The first paired test used `f0fab15d` on BLONG cutouts from o068, o118 and o135. The plate scales agreed and the largest aperture-angle difference was 0.0018°. Each target field drew its external references only from the other two pointings. Across 47 matched bright stars, the original local correction gave a median core RMS improvement of 12.8%. Adding external references gave 37.9%, with 41 stars improving by more than 1% and zero worsening by more than 1%. Five-to-one held-out evaluation gave 36.6% and alternate halves gave 39.5%. One star worsened by 2.0% in the alternate-halves test. It had a 26%-flux neighbor 3.1 pixels away and a peak of 398 MJy/sr. The full six-dither fit rejected its external correction on held-out pixels.

Among 78 companion injections absent from both control and candidate catalogs, the largest additional loss of residual signal was 9.4% of the planted amplitude. Median core gains were 70.2% in eight saturation-catalog matches and 27.6% in 39 unsaturated matches. For 41 stars with core improvements above 1%, the corrected core RMS still exceeded the propagated core error by a median factor of 9.5 and the measured local sky scatter by a factor of 4.8. A corrected-cutout saturation-origin comparison is reported separately from this first trial.

Direct GWCS/DQ sampling in the first 47 F480M cutout stars found a SATURATED central sample in at least one of six dithers for 21 stars. All 47 had finite calibrated samples without DO_NOT_USE or NON_SCIENCE at all 29 core positions in at least three exposures. The stricter unsaturated mask yielded at least one core pixel in 38 stars, with a median 23.9% RMS gain, 28 improving by more than 1% and zero worsening by more than 1%. Requiring at least 15 of 29 core pixels yielded 33 stars and a median 28.9% gain. The example with the largest dark saturated hole had zero unsaturated core pixels in three dithers. [JWST ramp fitting](https://github.com/spacetelescope/jwst/blob/main/docs/jwst/ramp_fitting/description.rst)

On the 47 matched bright stars after the saturation-origin correction, frozen external-only fits at full strength gave median gains of 44.8% in the native mosaic, 45.9% in five-to-one transfer and 44.9% in alternate halves. One star worsened by 2.0% in the alternate halves. For 78 undetected injected companions, the worst change was a loss of 9.5% of the planted amplitude. At half strength the corresponding median gains were 28.5%, 28.3% and 29.4%, with zero greater-than-1% regressions against the control and a maximum 4.7% input loss. Compared directly to the native local m7, full-strength external-only fitting improved 31 stars and worsened 9 by more than 1%. This tradeoff is why the full-field all-external trial is a separate sample comparison.


In the same corrected-origin trial, equal-weight averaging of supported local and external corrections improved 41/47 stars by more than 1% against the control, with zero worsening. Median gains were 43.1% on the mosaic, 44.0% five-to-one and 45.6% on alternate halves. Relative to the native local m7, 32/47 improved, 4 worsened, and the largest regression was 15.8%. The worst undetected-companion loss was 9.5% of the input. The comparison tool reports these individual tradeoffs for the full-field science sample.
