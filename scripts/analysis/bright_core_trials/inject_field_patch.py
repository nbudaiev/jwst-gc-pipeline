"""Generate sparse artificial companions, co-moving on the sky in both bands.

Uses real uninjected m7 catalogs only to choose parents and veto occupied
positions. Each arm must perform all detection and fitting blind to the truth.
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table
from compare_field_catalogs import positions
from dither_population import CoreGrid
from jwst_gc_pipeline.frame_wcs import frame_wcs
from scipy.ndimage import gaussian_filter

BANDS = {"F212N": "nrcb2", "F480M": "nrcblong"}


def build_truth(baseline, fixed, rng):
    cats = {}
    for band in BANDS:
        pattern = f"{band.lower()}*merged*m7*dao_basic_vetted.fits"
        cats[band] = [
            Table.read(next((arm / "catalogs").glob(pattern)))
            for arm in (baseline, fixed)
        ]
    ft, lt = [cats[b][0] for b in BANDS]
    fs, ls = positions(ft), positions(lt)
    near, dist, _ = fs.match_to_catalog_sky(ls)
    back, _, _ = ls.match_to_catalog_sky(fs)
    parents = np.flatnonzero(
        (dist < 0.065 * u.arcsec)
        & (back[near] == np.arange(len(ft)))
        & ~ft["is_saturated"]
        & ~lt["is_saturated"][near]
        & (np.asarray(ft["nmatch_good"]) >= 4)
        & (np.asarray(lt["nmatch_good"])[near] >= 4)
        & (np.asarray(ft["flux"]) > 600)
        & (np.asarray(lt["flux"])[near] > 400)
    )
    sky_sets = {band: [positions(t) for t in tables] for band, tables in cats.items()}
    mosaic = next((baseline / "F212N/pipeline").glob("*-merged_data_i2d.fits"))
    from astropy.wcs import WCS

    with fits.open(mosaic) as h:
        w = WCS(h["SCI"].header).celestial
        ny, nx = h["SCI"].shape
    result = []
    for i in rng.permutation(parents):
        j = near[i]
        separation = (0.125, 0.25, 0.50)[len(result) % 3]
        contrast = (0.03, 0.1, 0.3)[(len(result) // 3) % 3]
        for angle in rng.uniform(0, 360, 25):
            site = fs[i].directional_offset_by(angle * u.deg, separation * u.arcsec)
            x, y = w.world_to_pixel(site)
            if min(x, y, nx - 1 - x, ny - 1 - y) < 18:
                continue
            if (
                result
                and np.min(
                    np.hypot(x - np.asarray(result)[:, 2], y - np.asarray(result)[:, 3])
                )
                < 20
            ):
                continue
            if any(
                site.separation(c).min().arcsec < r
                for band, r in [("F212N", 0.040), ("F480M", 0.075)]
                for c in sky_sets[band]
            ):
                continue
            result.append(
                (
                    site.ra.deg,
                    site.dec.deg,
                    x,
                    y,
                    ft["flux"][i] * contrast,
                    lt["flux"][j] * contrast,
                    separation,
                    contrast,
                    fs[i].ra.deg,
                    fs[i].dec.deg,
                )
            )
            break
        if len(result) >= 54:
            break
    if not result:
        raise RuntimeError("No eligible test positions")
    return Table(
        rows=result,
        names=(
            "ra",
            "dec",
            "mosaic_x",
            "mosaic_y",
            "F212N_flux",
            "F480M_flux",
            "separation_arcsec",
            "contrast",
            "parent_ra",
            "parent_dec",
        ),
    )


def inject_frame(source, out, band, grid, truth, rng):
    w = frame_wcs(str(source))
    coords = SkyCoord(truth["ra"], truth["dec"], unit="deg")
    xs, ys = w.world_to_pixel(coords)
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    temp = out.with_suffix(".part")
    if sys.platform == "darwin":
        subprocess.run(["cp", "-c", str(source), str(temp)], check=True)
    else:
        shutil.copyfile(source, temp)
    visited = np.zeros(len(xs), bool)
    with fits.open(temp, mode="update", memmap=False) as h:
        sci, err, variance = [h[key].data for key in ("SCI", "ERR", "VAR_POISSON")]
        dq = h["DQ"].data
        yy, xx = np.mgrid[-12:13, -12:13]
        for i, (x, y) in enumerate(zip(xs, ys)):
            if not np.isfinite(x + y):
                continue
            ix, iy = int(np.rint(x)), int(np.rint(y))
            if min(ix, iy, sci.shape[1] - ix - 1, sci.shape[0] - iy - 1) < 15:
                continue
            sl = np.s_[iy - 12 : iy + 13, ix - 12 : ix + 13]
            gain_area = (
                np.isfinite(sci[sl])
                & np.isfinite(variance[sl])
                & (sci[sl] > 0)
                & (variance[sl] > 0)
            )
            if not gain_area.any():
                continue
            gain = float(np.median(sci[sl][gain_area] / variance[sl][gain_area]))
            # A slight broadening and the measured empirical core avoid drawing
            # exact copies of the production hybrid fitting model.
            profile = grid.spline(x, y).ev(yy + iy - y, xx + ix - x)
            profile = gaussian_filter(np.maximum(profile, 0), 0.20)
            profile *= np.clip(12 - np.hypot(xx + ix - x, yy + iy - y), 0, 1)
            signal = profile * (truth[f"{band}_flux"][i] / profile.sum())
            added_var = signal / gain
            sci[sl] += rng.poisson(signal * gain) / gain
            variance[sl] += added_var
            err[sl] = np.sqrt(err[sl] ** 2 + added_var)
            visited[i] = np.isfinite(sci[iy, ix]) and (dq[iy, ix] & 3) == 0
        h.flush()
    temp.rename(out)
    return visited


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("obs")
    p.add_argument("baseline", type=Path)
    p.add_argument("fixed", type=Path)
    p.add_argument("cal", type=Path)
    p.add_argument("cores", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    rng = np.random.default_rng(41500 + int(args.obs))
    truth = build_truth(args.baseline, args.fixed, rng)
    for band, det in BANDS.items():
        grid = CoreGrid(
            args.cores / f"epsf_core_{det.replace('long', '5')}_{band.lower()}.fits"
        )
        coverage = np.zeros(len(truth), int)
        frames = sorted(args.cal.glob(f"jw10678{args.obs}*_{det}_cal.fits"))
        if len(frames) != 6:
            raise ValueError(f"{det} has {len(frames)} frames")
        for frame in frames:
            coverage += inject_frame(
                frame, args.output / frame.name, band, grid, truth, rng
            )
        truth[band + "_exposures"] = coverage
    truth.write(args.output / "truth.ecsv")
    print(
        f"{args.obs} injected {len(truth)} two-band companions in 12 detector frames",
        flush=True,
    )


if __name__ == "__main__":
    main()
