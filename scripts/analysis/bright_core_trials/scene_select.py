"""Recreate deterministic disjoint bright and calibration samples from the mosaics."""

import argparse
import csv
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scene_data import PATCHES, sky_plane
from scene_model import RAD as R
from scene_model import SKY
from scene_model import XX as X
from scene_model import YY as Y
from scipy import ndimage
from scipy.spatial import cKDTree

CENTERS = {
    "068": [(266.55867, -28.94008), (266.55707, -28.97162), (266.5350538, -28.8927778)],
    "118": [(266.69528, -28.53826), (266.68613, -28.50986), (266.6944283, -28.4543557)],
    "135": [(266.87185, -28.32830), (266.83694, -28.30505), (266.8387822, -28.3310414)],
}


def sample(sci, res, err, filt, seed, bright_tail=False):
    good = np.isfinite(sci) & np.isfinite(res) & np.isfinite(err) & (err > 0)
    sc = np.where(good, sci, -np.inf)
    region = np.zeros_like(good)
    region[12:-12, 12:-12] = True
    maxima = (sc == ndimage.maximum_filter(sc, 3)) & good & region
    sky = np.nanmedian(sci[good])
    py, px = np.where(maxima & (sc > sky + 5 * err))
    peak = sc[py, px] - sky
    tree = cKDTree(np.c_[px, py])
    records = []
    # Bright, non-flat peaks. Exposure-level saturation is tested separately
    # on the cal data. These cuts select a conservative mosaic brightness range.
    lo, hi = (140.0, 10500.0) if filt == "F212N" else (45.0, 390.0)
    if bright_tail:
        lo, hi = (10500.0, 40000.0) if filt == "F212N" else (390.0, 4000.0)
    for i in np.random.default_rng(seed).permutation(len(px)):
        x, y = px[i], py[i]
        if not lo < peak[i] < hi:
            continue
        sl = np.s_[y - 10 : y + 11, x - 10 : x + 11]
        if not good[sl].all():
            continue
        raw = sci[sl]
        md = raw - res[sl]
        near = tree.query_ball_point([x, y], 10)
        if any(
            k != i
            and peak[k]
            > peak[i] * (0.15 if np.hypot(x - px[k], y - py[k]) < 5 else 0.48)
            for k in near
        ):
            continue
        _, noise = sky_plane(res[sl])
        mp = md - np.median(md[SKY])
        amp = np.sum(mp[R <= 3])
        gw = np.maximum(mp, 0) * np.exp(-(R**2) / (2 * 1.5**2))
        cx = float(np.sum(gw * X) / max(gw.sum(), 1e-8)) * 1.45
        cy = float(np.sum(gw * Y) / max(gw.sum(), 1e-8)) * 1.45
        localpeak = raw[10, 10] - np.median(raw[SKY])
        if amp <= 0 or max(abs(cx), abs(cy)) > 0.85 or mp[10, 10] < 0.45 * localpeak:
            continue
        if not lo < localpeak < hi or localpeak / max(noise, err[y, x]) < 25:
            continue
        records.append((x, y, localpeak))
    # Disjoint 21x21 stamps ensure a single residual pixel never serves two stars.
    cells = {}
    out = []
    for x, y, localpeak in records:
        ix, iy = x // 21, y // 21
        near = [
            p
            for a in (-1, 0, 1)
            for b in (-1, 0, 1)
            for p in cells.get((ix + a, iy + b), [])
        ]
        if any(abs(x - nx) < 21 and abs(y - ny) < 21 for nx, ny in near):
            continue
        cells.setdefault((ix, iy), []).append((x, y))
        out.append((x, y, localpeak))
    return out


def positions(filt, directories):
    for obs, centers in CENTERS.items():
        stem = f"jw10678-o{obs}_t001_nircam_clear-{filt.lower()}-merged"

        def locate(suffix, stem=stem):
            path = stem + suffix
            return next(
                (d / path for d in directories if (d / path).is_file()), Path(path)
            )

        with (
            fits.open(locate("_i2d.fits")) as sh,
            fits.open(
                locate("_resbgsub_hybpsf_m7_daophot_basic_mergedcat_residual_i2d.fits")
            ) as rh,
        ):
            sci = sh["SCI"]
            w = WCS(sci.header).celestial
            size = 640 if filt == "F212N" else 318
            for i, (patch, (ra, dec)) in enumerate(zip(PATCHES, centers, strict=True)):
                x, y = np.rint(w.world_to_pixel_values(ra, dec)).astype(int)
                x0 = max(0, x - size)
                y0 = max(0, y - size)
                sl = np.s_[
                    y0 : min(sci.shape[0], y + size), x0 : min(sci.shape[1], x + size)
                ]
                s, r, e = [
                    h.data[sl].astype(float) for h in (sci, rh["SCI"], sh["ERR"])
                ]
                for bright in (True, False):
                    for xx, yy, peak in sample(
                        s, r, e, filt, 10678 + int(obs) + i, bright
                    ):
                        if not bright and peak < (1000 if filt == "F212N" else 100):
                            continue
                        yield {
                            "filter": filt,
                            "obs": obs,
                            "patch": patch,
                            "x": int(xx + x0),
                            "y": int(yy + y0),
                            "bright_target": str(int(bright)),
                        }


if __name__ == "__main__":
    pa = argparse.ArgumentParser(description=__doc__)
    pa.add_argument("--data-dir", type=Path, nargs="+", required=True)
    pa.add_argument("--output", type=Path, required=True)
    args = pa.parse_args()
    with args.output.open("w", newline="") as h:
        w = csv.DictWriter(
            h, fieldnames=["filter", "obs", "patch", "x", "y", "bright_target"]
        )
        w.writeheader()
        for f in ("F212N", "F480M"):
            w.writerows(positions(f, args.data_dir))
