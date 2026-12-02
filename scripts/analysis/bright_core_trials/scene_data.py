"""Read the fixed evaluation and calibration coordinates from paired FITS mosaics."""

import csv
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scene_model import CORE, RAD, SKY, XX, YY

PATCHES = ("stage14", "stage15", "moduleB")


def sky_plane(stamp):
    a = np.stack((np.ones_like(XX), XX / 10, YY / 10), -1)
    good = SKY & np.isfinite(stamp)
    for _ in range(3):
        b = np.linalg.lstsq(a[good], stamp[good], rcond=None)[0]
        residual = stamp - a @ b
        med = np.median(residual[good])
        noise = max(1e-6, 1.4826 * np.median(abs(residual[good] - med)))
        good = SKY & (abs(residual - med) < 3.5 * noise)
    return a @ b, noise


def extract(filt, directory, positions):
    if positions is None:
        from scene_select import positions as select_positions

        entries = list(select_positions(filt, directory))
    else:
        with positions.open() as f:
            entries = list(csv.DictReader(f))
    arrays = []
    labels = []
    aux = []
    for obs in ("068", "118", "135"):
        stem = f"jw10678-o{obs}_t001_nircam_clear-{filt.lower()}-merged"

        def file(suffix, stem=stem):
            name = stem + suffix
            return next(
                (p / name for p in directory if (p / name).is_file()), Path(name)
            )

        with (
            fits.open(file("_i2d.fits")) as sci,
            fits.open(
                file("_resbgsub_hybpsf_m7_daophot_basic_mergedcat_residual_i2d.fits")
            ) as m7,
        ):
            w = WCS(sci["SCI"].header).celestial
            wr = WCS(m7["SCI"].header).celestial
            science = sci["SCI"].data
            residual = m7["SCI"].data
            err = sci["ERR"].data
            if (
                science.shape != residual.shape
                or sci["SCI"].header["BUNIT"] != m7["SCI"].header["BUNIT"]
            ):
                raise ValueError("Paired mosaic grid or unit mismatch")
            for e in entries:
                if e["filter"] != filt or e["obs"] != obs:
                    continue
                x, y = int(e["x"]), int(e["y"])
                ra, dec = w.pixel_to_world_values(x, y)
                xr, yr = wr.world_to_pixel_values(ra, dec)
                if np.hypot(xr - x, yr - y) > 0.02:
                    raise ValueError("Mosaic WCS mismatch")

                def stamp(a, dx=0, dy=0, x=x, y=y):
                    return a[
                        y + dy - 10 : y + dy + 11, x + dx - 10 : x + dx + 11
                    ].astype("f8")

                raw = stamp(science)
                res = stamp(residual)
                unc = stamp(err)
                sky, noise = sky_plane(res)
                model = raw - res
                model -= np.median(model[SKY])
                amp = model[CORE].sum()
                peak = raw[10, 10] - np.median(raw[SKY])
                g = np.maximum(model, 0) * np.exp(-(RAD**2) / (2 * 1.5**2))
                cx, cy = 1.45 * np.asarray([(g * XX).sum(), (g * YY).sum()]) / g.sum()
                blank = np.zeros_like(raw)
                blank[:] = np.nan
                bx = by = np.nan
                if e["bright_target"] == "1":
                    best = np.inf
                    for angle in np.arange(8) * np.pi / 4:
                        dx, dy = np.rint(
                            34 * np.array([np.cos(angle), np.sin(angle)])
                        ).astype(int)
                        r = stamp(residual, dx, dy)
                        image = stamp(science, dx, dy)
                        if r.shape != raw.shape or not np.isfinite(r + image).all():
                            continue
                        # Choose the lowest *rendered* off-star flux. The blank
                        # residual is unseen during this choice.
                        quality = np.percentile((image - r)[RAD <= 5], 90)
                        if quality < best:
                            best = quality
                            blank = r
                            bx = x + dx
                            by = y + dy
                    if np.isfinite(blank).all():
                        blank = blank - sky_plane(blank)[0]
                arrays.append(
                    np.array((raw, model, res - sky, unc, sky, blank), dtype="f4")
                )
                labels.append(
                    (
                        int(obs),
                        PATCHES.index(e["patch"]),
                        x,
                        y,
                        cx,
                        cy,
                        amp,
                        peak,
                        noise,
                        int(e["bright_target"]),
                    )
                )
                aux.append((ra, dec, bx, by))
    return np.array(arrays), np.array(labels), np.array(aux)
