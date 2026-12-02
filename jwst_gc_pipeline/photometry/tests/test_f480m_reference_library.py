import hashlib

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

from jwst_gc_pipeline.photometry import adaptive_f480m as local
from jwst_gc_pipeline.photometry.f480m_reference_library import Geometry, apply_library


def images(folder, obs, ra, centers, angle=90):
    folder.mkdir()
    yy, xx = np.mgrid[:196, :196]
    model = np.zeros(xx.shape, dtype="f4")
    residual = np.zeros_like(model)
    for x, y, peak in centers:
        r2 = (xx - x) ** 2 + (yy - y) ** 2
        model += peak * np.exp(-r2 / 4)
        residual += 0.025 * peak * np.exp(-r2 / 3)
    w = WCS(naxis=2)
    w.wcs.crpix = [98, 98]
    w.wcs.crval = [ra, -28.9]
    w.wcs.cdelt = [-0.063 / 3600, 0.063 / 3600]
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    header = w.to_header()
    header["BUNIT"] = "MJy/sr"
    header["PA_APER"] = angle
    paths = []
    for name, img in (
        ("science", model + residual),
        ("residual", residual),
        ("model", model),
    ):
        p = folder / (name + ".fits")
        meta = fits.PrimaryHDU()
        for k, v in {
            "FILTER": "F480M",
            "PUPIL": "CLEAR",
            "INSTRUME": "NIRCAM",
            "DETECTOR": "NRCBLONG",
            "PROGRAM": "10678",
            "OBSERVTN": obs,
        }.items():
            meta.header[k] = v
        fits.HDUList(
            [
                meta,
                fits.ImageHDU(img, header, name="SCI"),
                fits.ImageHDU(np.ones_like(model), name="ERR"),
                fits.BinTableHDU(
                    Table(
                        {
                            "PROGRAM": ["10678"],
                            "OBSERVTN": [obs],
                            "DETECTOR": ["NRCBLONG"],
                            "PA_APER": [angle],
                        }
                    ),
                    name="HDRTAB",
                ),
            ]
        ).writeto(p)
        paths.append(p)
    return paths


def test_library_transfers_and_is_reversible(tmp_path):
    target = images(tmp_path / "target", "001", 266.5, [(90, 90, 1200)])
    grid = [
        (22 + 35 * i, 22 + 35 * j, 150 + 3 * i + j) for i in range(5) for j in range(5)
    ]
    a = images(tmp_path / "a", "002", 266.55, grid)
    b = images(tmp_path / "b", "003", 266.6, grid)
    originals = [hashlib.sha256(p.read_bytes()).hexdigest() for p in target]
    out = tmp_path / "result"
    result = apply_library(*target, [a[:2], b[:2]], out)
    assert result["external_stars"] == 1
    rows, patch = local.read_correction(out / "residual.fits")
    assert len(rows) == len(patch) == 1 and rows["other_pointing"][0]
    r = fits.getdata(out / "residual.fits", "SCI").copy()
    m = fits.getdata(out / "model.fits", "SCI")
    assert r[90, 90] < fits.getdata(target[1], "SCI")[90, 90]
    np.testing.assert_allclose(r + m, fits.getdata(target[0], "SCI"), atol=0.00025)
    local.add_to_render(r, rows, patch, sign=1)
    np.testing.assert_allclose(r, fits.getdata(target[1], "SCI"), atol=0.00001)
    assert originals == [hashlib.sha256(p.read_bytes()).hexdigest() for p in target]
    with pytest.raises(FileExistsError):
        apply_library(*target, [a[:2], b[:2]], out)
    with pytest.raises(ValueError, match="already contains"):
        apply_library(
            target[0],
            out / "residual.fits",
            out / "model.fits",
            [a[:2]],
            tmp_path / "again",
        )


def test_mixed_detector_context_and_roll():
    w = WCS(naxis=2)
    ctx = np.ones((1, 20, 20), dtype=np.int32)
    d = Geometry(
        w,
        np.eye(2),
        frozenset(),
        np.array(["NRCALONG", "NRCBLONG"]),
        np.array([0.0, 0.01]),
        ctx,
    )
    assert d.signature(10, 10) == ("NRCALONG", 0.0)
    ctx[0, 10, 12] = 3
    assert not d.signature(10, 10)[0]
    d.detectors[:] = "NRCALONG"
    d.roll = np.array([359.99, 0.01])
    assert d.signature(10, 10)[0] == "NRCALONG"
    d.roll = np.array([350.0, 10.0])
    assert not d.signature(10, 10)[0]


def test_duplicate_stars_do_not_fill_the_reference_bank(tmp_path):
    target = images(tmp_path / "target", "001", 266.5, [(90, 90, 1200)])
    stars = [
        (22 + 35 * i, 22 + 35 * j, 150 + 3 * i + j) for i in range(5) for j in range(5)
    ]
    a = images(tmp_path / "a", "002", 266.55, stars)
    b = images(tmp_path / "b", "003", 266.55, stars)
    out = tmp_path / "result"
    report = apply_library(*target, [a[:2], b[:2]], out)
    assert report["external_stars"] == 0
    with fits.open(out / "residual_adaptive_stars.fits") as h:
        row = h["REFERENCE_TRIALS"].data[0]
        assert row["decision"] == "insufficient matched peers"
        assert row["external_peers"] < 12
    with pytest.raises(ValueError, match="also contributes"):
        apply_library(*target, [target[:2]], tmp_path / "overlap")
    with fits.open(b[0], mode="update") as h:
        h[0].header["FILTER"] = "F212N"
    with pytest.raises(ValueError, match="must both be"):
        apply_library(*target, [b[:2]], tmp_path / "filter")


def test_unverified_mosaic_primary_detector_abstains(tmp_path):
    path = images(tmp_path / "images", "001", 266.5, [(90, 90, 1200)])[0]
    with fits.open(path) as h:
        del h["HDRTAB"]
        assert h[0].header["DETECTOR"] == "NRCBLONG"
        assert not Geometry.read(h).signature(90, 90)[0]


def test_omit_unchanged_writes_only_audit(tmp_path):
    target = images(tmp_path / "target", "001", 266.5, [(90, 90, 1200)])
    reference = images(tmp_path / "ref", "002", 266.55, [(60, 60, 200)])
    result = tmp_path / "result"
    report = apply_library(*target, [reference[:2]], result, omit_unchanged=True)
    assert (
        report["bright_targets"]
        == report["attempted"]
        == report["reference_scans"]
        == 1
    )
    assert report["matched_peer_trials"] == report["incremental_nonzero"] == 0
    assert not report["published_mosaics"]
    assert {f.name for f in result.iterdir()} == {
        "reference_library.json",
        "reference_trials.ecsv",
    }
    trials = Table.read(result / "reference_trials.ecsv")
    assert trials["decision"].tolist() == ["insufficient matched peers"]


def test_no_targets_skips_reference_scans(tmp_path):
    target = images(tmp_path / "target", "001", 266.5, [(90, 90, 150)])
    ref = images(tmp_path / "ref", "002", 266.55, [(90, 90, 150)])
    result = tmp_path / "out"
    report = apply_library(*target, [ref[:2]], result, omit_unchanged=True)
    assert (
        report["bright_targets"]
        == report["attempted"]
        == report["reference_scans"]
        == 0
    )
    assert not report["published_mosaics"] and not list(result.glob("*.fits"))


def test_incompatible_pointing_grid_abstains(tmp_path):
    target = images(tmp_path / "target", "001", 266.5, [(90, 90, 1200)])
    refs = images(tmp_path / "refs", "002", 266.55, [(90, 90, 200)])
    for image in refs[:2]:
        with fits.open(image, mode="update") as hd:
            hd["SCI"].header["CDELT1"] *= 1.02
    dest = tmp_path / "result"
    report = apply_library(*target, [refs[:2]], dest, omit_unchanged=True)
    assert (
        report["reference_inventory"][0]["status"]
        == "incompatible plate scale or orientation"
    )
    assert report["attempted"] == 1 and not report["published_mosaics"]
