"""Regression tests for the supported F480M coadd product and its audit trail."""

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from jwst_gc_pipeline.photometry.adaptive_f480m import correct_mosaic
from jwst_gc_pipeline.photometry.bright_scene import RAD


def _image(path, data, offset=0):
    w = WCS(naxis=2)
    w.wcs.crpix = [50 + offset, 50]
    w.wcs.cdelt = [-0.063 / 3600, 0.063 / 3600]
    w.wcs.crval = [266, -29]
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    sci = fits.ImageHDU(data.astype("f4"), header=w.to_header(), name="SCI")
    sci.header["BUNIT"] = "MJy/sr"
    fits.HDUList(
        [
            fits.PrimaryHDU(),
            sci,
            fits.ImageHDU(np.ones_like(data, dtype="f4"), name="ERR"),
        ]
    ).writeto(path)


@pytest.mark.parametrize("terminal", [False, True])
def test_render_pair_sums_to_original_and_records_all_updates(tmp_path, terminal):
    rng = np.random.default_rng(10678)
    residual = rng.normal(12, 0.2, (220, 290))
    model = np.zeros_like(residual)
    primary = np.exp(-(RAD**2) / 3)
    for y in range(18, 205, 35):
        for x in range(18, 275, 35):
            b = np.s_[y - 10 : y + 11, x - 10 : x + 11]
            amplitude = rng.uniform(430, 800)
            model[b] += amplitude * primary
            residual[b] += 0.03 * amplitude * np.exp(-(RAD**2) / 2)
    science = model + residual
    science[18, 18] = np.nan
    for name, data in [("science", science), ("raw", residual), ("model", model)]:
        _image(tmp_path / f"{name}.fits", data)
    output = tmp_path / "output.fits"
    audit = correct_mosaic(
        tmp_path / "science.fits",
        tmp_path / "raw.fits",
        output_path=output,
        model_path=tmp_path / "model.fits",
        validate=True,
        terminal=terminal,
    )
    with (
        fits.open(audit) as ah,
        fits.open(output) as rh,
        fits.open(tmp_path / "model.fits") as mh,
    ):
        rows, patches = ah["STARS"].data, ah["MODEL_ADD"].data
        assert len(rows) > 0
        assert bool(rh[0].header["ADAPTERM"]) == terminal
        if terminal:
            assert not np.any(patches[:, RAD[6:15, 6:15] >= 3])
        assert len(rows) == len(patches) == rh[0].header["NADAPF48"]
        assert np.all(np.isfinite(rows["core_heldout"]))
        assert np.median(rows["core_after"]) < np.median(rows["core_before"])
        added = np.zeros_like(model)
        for (x, y), patch in zip(zip(rows["x"], rows["y"]), patches):
            added[y - 4 : y + 5, x - 4 : x + 5] += patch
        np.testing.assert_allclose(mh["SCI"].data, model + added, rtol=1e-6, atol=1e-5)
        np.testing.assert_allclose(
            rh["SCI"].data, residual - added, rtol=1e-6, atol=1e-5
        )
    with pytest.raises(ValueError, match="already applied"):
        correct_mosaic(tmp_path / "science.fits", output)


def test_unaligned_or_empty_calibration(tmp_path):
    zeros = np.zeros((32, 32), "f4")
    science, render = (tmp_path / name for name in ("science.fits", "render.fits"))
    _image(science, zeros)
    _image(render, zeros, offset=0.1)
    with pytest.raises(ValueError, match="WCS differ"):
        correct_mosaic(science, render)
    _image(tmp_path / "aligned.fits", zeros)
    audit = correct_mosaic(
        science, tmp_path / "aligned.fits", output_path=tmp_path / "out.fits"
    )
    with fits.open(audit) as h:
        assert len(h["STARS"].data) == 0
        assert h["MODEL_ADD"].data.shape == (0, 9, 9)


def test_dual_seed_keeps_only_distinct_offaxis_neighbors():
    from astropy.table import Table
    from jwst_gc_pipeline.photometry.adaptive_f480m import preserve_offaxis_seeds

    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [266, -29]
    w.wcs.crpix = [30, 30]
    w.wcs.cdelt = [-0.063 / 3600, 0.063 / 3600]
    fixed_xy = np.array([[30, 30], [35, 30], [48, 30]])
    raw_xy = np.array([[31, 30], [34.8, 30], [37, 30], [41, 30], [47.5, 30]])
    fixed = Table(
        {
            "skycoord": w.pixel_to_world(*fixed_xy.T),
            "flux": [900, 45, 70],
            "seed_origin": ["prev", "i2d", "prev"],
        }
    )
    fixed.meta["DEDUPMAS"] = 80.0
    raw = Table(
        {
            "skycoord": w.pixel_to_world(*raw_xy.T),
            "flux": [5, 10, 15, 20, 25],
            "seed_origin": ["i2d"] * len(raw_xy),
        }
    )
    parents = Table({"x": [30], "y": [30]})
    retained = preserve_offaxis_seeds(fixed, raw, parents, w)
    assert list(retained["flux"]) == [900, 45, 70, 15]
    assert list(retained["seed_original_residual"]) == [False, False, False, True]
