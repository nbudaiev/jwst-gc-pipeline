"""Project selected mosaic core pixels into their calibrated NIRCam detector samples."""

from contextlib import nullcontext
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from jwst_gc_pipeline.photometry.f480m_reference_library import _detector_name


def _exposures(folder):
    cutouts = sorted(folder.glob("*_cal_cutout_common.fits"))
    return cutouts or sorted(folder.glob("*_crf.fits"))


def measure(rows, stamps, science_path, core, open_native=None):
    """Audit calibrated and saturation flags at the 29 nearest native core samples.

    Positive finite SCI/ERR and the absence of DO_NOT_USE and NON_SCIENCE
    define calibrated support. Strict support also excludes SATURATED. The
    result is a nearest-center audit; drizzle footprints can span several
    pixels. Counts equal to -1 mean the detector exposure set was unavailable.
    """
    science_path = Path(science_path)
    counts = [
        "central_calibrated_dithers",
        "central_unsaturated_dithers",
        "central_saturated_dithers",
        "core_pixels_calibrated_in_3",
        "core_pixels_unsaturated_in_3",
    ]
    metrics = [
        "control_strict_core",
        "native_fixed_strict_core",
        "library_strict_core",
        "strict_gain_vs_fixed_pct",
    ]
    for name in counts:
        rows[name] = np.full(len(rows), -1, dtype=int)
    for name in metrics:
        rows[name] = np.full(len(rows), np.nan)
    if not len(rows):
        return {"status": "no affected stars"}
    from stdatamodels.jwst import datamodels

    hd = fits.getheader(science_path, "SCI")
    plate = WCS(hd).celestial
    yy, xx = np.nonzero(core)
    xx = xx - core.shape[1] // 2
    yy = yy - core.shape[0] // 2
    middle = np.flatnonzero((xx == 0) & (yy == 0))[0]
    files = _exposures(science_path.parent)
    inventory = {}
    for file in files:
        if file.is_file():
            detector = _detector_name(fits.getval(file, "DETECTOR").upper())
        elif open_native is not None:
            # Packed campaign frames retain their original names. Validate
            # the contributing detector in the unpacked FITS before sampling.
            detector = next(
                (
                    name
                    for name in ("NRCALONG", "NRCBLONG")
                    if f"_{name.lower()}_" in file.name.lower()
                ),
                None,
            )
        else:
            continue
        inventory.setdefault(detector, []).append(file)
    outcomes = {}
    for detector in set(rows["detector"]):
        indices = np.flatnonzero(rows["detector"] == detector)
        inputs = inventory.get(detector, [])
        info = {"affected": len(indices), "files": [str(f.resolve()) for f in inputs]}
        outcomes[str(detector)] = info
        if len(inputs) != 6:
            info["status"] = f"{len(inputs)} of 6 calibrated exposures available"
            continue
        x = np.asarray(rows["x"][indices])[:, None] + xx
        y = np.asarray(rows["y"][indices])[:, None] + yy
        ra, dec = plate.pixel_to_world_values(x, y)
        calibrated = np.zeros(x.shape, dtype=int)
        strict = np.zeros_like(calibrated)
        saturated = np.zeros_like(calibrated)
        available = 0
        for path in inputs:
            with open_native(path) if open_native else nullcontext(path) as source:
                if source is None:
                    continue
                with datamodels.open(source) as model:
                    if (
                        _detector_name(str(model.meta.instrument.detector).upper())
                        != detector
                    ):
                        raise ValueError(
                            f"Detector name differs from the calibrated data for {path}"
                        )
                    available += 1
                    dx, dy = model.meta.wcs.invert(
                        ra.ravel(), dec.ravel(), with_bounding_box=False
                    )
                    ix, iy = (np.rint(v).reshape(x.shape) for v in (dx, dy))
                    use = (
                        (ix >= 0)
                        & (ix < model.data.shape[1])
                        & (iy >= 0)
                        & (iy < model.data.shape[0])
                    )
                    ix, iy = ix[use].astype(int), iy[use].astype(int)
                    dq = model.dq[iy, ix]
                    valid = (
                        np.isfinite(model.data[iy, ix])
                        & np.isfinite(model.err[iy, ix])
                        & (model.err[iy, ix] > 0)
                        & ((dq & (1 | 512)) == 0)
                    )
                    calibrated[use] += valid
                    strict[use] += valid & ((dq & 2) == 0)
                    saturated[use] += (dq & 2) != 0
        if available != 6:
            info["status"] = f"{available} of 6 calibrated exposures available"
            continue
        rows["central_calibrated_dithers"][indices] = calibrated[:, middle]
        rows["central_unsaturated_dithers"][indices] = strict[:, middle]
        rows["central_saturated_dithers"][indices] = saturated[:, middle]
        rows["core_pixels_calibrated_in_3"][indices] = (calibrated >= 3).sum(axis=1)
        rows["core_pixels_unsaturated_in_3"][indices] = (strict >= 3).sum(axis=1)
        for j, i in enumerate(indices):
            usable = strict[j] >= 3
            if not usable.any():
                continue
            rms = [
                float(np.sqrt(np.mean(stamp[core][usable] ** 2)))
                for stamp in stamps[i][1:]
            ]
            for name, value in zip(metrics[:3], rms):
                rows[name][i] = value
            if rms[1] > 0:
                rows["strict_gain_vs_fixed_pct"][i] = 100 * (1 - rms[2] / rms[1])
        info["status"] = "checked"
    return {"status": "evaluated per detector", "detectors": outcomes}
