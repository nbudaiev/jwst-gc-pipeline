# Protected native NIRCam fits

These experiments fit the archived spatial ePSF directly to calibrated detector rates, drizzle the fitted residuals, and compare them with released m7 at the same output pixels. A protected fit jointly models the primary, its position, a sky plane, and 24 possible nearby sources at eight position angles and three radii. Signed neighbor amplitudes have Gaussian priors. The subtraction removes only the primary model, including its compact shape adjustment learned from other stars. Neighbor light and the sky remain in the output.

## Inputs and commands

Use six MAST CAL exposures per observation and detector, the published science/m7 FITS pairs documented in [the mosaic experiment](scene_notes.md), and the matching four-times-sampled reference grids. F212N uses NRCB2 for o068/o118 and NRCB4 for the o135 example. F480M uses NRCBLONG, called NRCB5 in the reference archive. Python requires NumPy, SciPy, Astropy, drizzle, Pillow and Matplotlib. [Archived ePSF grids](https://github.com/JWST-GC/epsfs/tree/7a09209bc0008e39c31577b855fbab1ac6d151c6)

Run from this directory. All three commands below write separate products per observation and filter. The explicit o135 targets identify the same sky position in the two filters.

```sh
python scene_native.py --cal /path/to/cal --grid /path/to/grids --data-dir /path/to/mosaics --out /path/to/outputs --obs 068 118 --inject
python scene_native.py --cal /path/to/cal --grid /path/to/grids --data-dir /path/to/mosaics --out /path/to/outputs --obs 135 --filter F212N --sw-detector nrcb4 --target 7577 1660 --inject
python scene_native.py --cal /path/to/cal --grid /path/to/grids --data-dir /path/to/mosaics --out /path/to/outputs --obs 135 --filter F480M --target 3737 779 --inject
python scene_native_products.py /path/to/outputs
```

The injection option computes both protected native products and their full-pipeline differential throughput. Supplying `--blend-dir` reads optional other-dither companion predictions from `dither_blends.py` for an additional two-source comparison. Those predictions are independent of the protected fit.

The default catalogue samples peaks in the first exposure without using m7 or subtraction error. For this discovery step it requires a central 5×5 free of DO_NOT_USE and SATURATED. In later photometry and resampling, a finite slope with DO_NOT_USE unset is usable even when later groups saturated. For a separately labelled initial trial, pass `--exclude-saturated` to mask SATURATED in all exposures. The independent `--include-saturated-candidates` discovery option admits finite late-saturation-flagged peaks into the initial comparison and calibration samples. Write these variants to different output directories.

## Same-grid and held-out checks

The mosaic HDRTAB preserves the CRPIX, CRVAL and CD values of each aligned input. The runner combines them with each actual CAL’s native SIP distortion. For post-hoc roll-corrected products, ROLLWBAK supplies the pre-roll celestial mapping on which Stage 3 originally resampled, preserving the output pixel indices. The runner uses the mosaic’s pixfrac, a square kernel and HDRTAB TMEASURE exposure weights. It verifies the exact list of contributing exposures at each output pixel through the CON bitplanes and records predicted versus archive WHT. Primary summaries require every pixel at radius ≤10 to have the complete expected set.

The raw science closure compares drizzled, unsubtracted CAL data against released SCI. The CSV gives both raw RMS and RMS after removal of an outer-annulus offset/gradient. The per-field median RMS after sky adjustment is under 0.06% of the peak on the selected bright sample. Weighted coverage agrees with the archived WHT. Centroid and flux estimates in PROTECTED_HELD come entirely from the other dithers. The local shape correction excludes every exposure of the target. For companion controls an archived ePSF, slightly broadened, is projected to a common sky position across every contributing CAL at 3% of primary flux. All target fits are repeated with the companion, including each leave-one-dither-out fit, then drizzled and scored in a 2.5-mosaic-pixel matched-template aperture.

## Outputs

Each `*_bright.fits` stores the source table, released M7, SCI, projected CAL science, protected native fit and held-dither products for complete bright stars. All science and residual planes retain the fitted background. EXPECTED_COUNT, SUPPLIED_COUNT and CONTEXT_MATCH enable a per-pixel coverage audit. SCI_DIFFERENCE shows the absolute pre-subtraction closure. The per-observation CSV includes every scored candidate and the per-star injection throughputs. The summary script cross-checks scored RMS against the FITS planes and makes shared-stretch figures showing the nearest median case in each field and the requested o135 position.
