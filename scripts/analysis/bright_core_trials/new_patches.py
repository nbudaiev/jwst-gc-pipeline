"""Spatial validation on unseen patches, selected only on footprint and position.

No star in a new patch enters the calibration bank. Include close neighbors and
a separate above-range brightness stratum. Coordinates are zero-based pixels.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS
from scene_data import extract, sky_plane
from scene_model import (
    CORE,
    FOLDS,
    RAD,
    RING,
    SKY,
    XX,
    YY,
    peer_features,
    predict,
    source_design,
)
from scene_patches import CENTERS
from scipy import ndimage
from scipy.spatial import cKDTree


def locations(sci, w, obs, filt):
    ny, nx = sci.shape
    half = 360 if filt == "F212N" else 180
    oldhalf = 640 if filt == "F212N" else 318
    previous = np.asarray(w.world_to_pixel_values(*np.array(CENTERS[obs]).T)).T.tolist()
    candidates = []
    for y in range(half, ny - half, half * 2):
        for x in range(half, nx - half, half * 2):
            if any(
                abs(x - u) < half + oldhalf + 64 and abs(y - v) < half + oldhalf + 64
                for u, v in previous
            ):
                continue
            b = sci[y - half : y + half : 24, x - half : x + half : 24]
            if np.isfinite(b).mean() > 0.9:
                candidates.append((x, y))
    chosen = []
    for _ in range(min(8, len(candidates))):
        d = [
            min(np.hypot(x - u, y - v) for u, v in previous + chosen)
            for x, y in candidates
        ]
        chosen.append(candidates.pop(np.argmax(d)))
    return chosen, half


def sources(sci, base, err, x0, y0, half, filt, seed, partial=False):
    sl = np.s_[y0 - half : y0 + half, x0 - half : x0 + half]
    raw, m7, sigma = sci[sl], base[sl], err[sl]
    safe = np.where(np.isfinite(raw), raw, -np.inf)
    valid = np.isfinite(raw + m7 + sigma) & (sigma > 0)
    med = np.nanmedian(raw)
    peaks = (safe == ndimage.maximum_filter(safe, 3)) & valid & (raw - med > 5 * sigma)
    yy, xx = np.where(peaks)
    val = raw[yy, xx] - med
    tree = cKDTree(np.c_[xx, yy])
    lo, mid, hi = (10500, 40000, 120000) if filt == "F212N" else (390, 4000, 15000)
    counts = {"candidate": 0, "invalid": 0, "unmodeled": 0, "shape": 0, "used": 0}
    accepted = []
    rng = np.random.default_rng(seed)
    for i in rng.permutation(len(val)):
        x, y = xx[i], yy[i]
        if not lo < val[i] < hi or min(x, y, 2 * half - x, 2 * half - y) < 12:
            continue
        counts["candidate"] += 1
        box = np.s_[y - 10 : y + 11, x - 10 : x + 11]
        observed = valid[box]
        has_missing_samples = not observed.all()
        if has_missing_samples != partial:
            counts["invalid"] += 1
            continue
        if (
            observed[9:12, 9:12].sum() < 5
            or observed[CORE].sum() < 12
            or observed[SKY].sum() < 35
        ):
            counts["invalid"] += 1
            continue
        sc, r, e = (
            np.where(observed, value[box], np.nan) for value in (raw, m7, sigma)
        )
        m = sc - r
        m = m - np.nanmedian(m[SKY])
        amp = np.nansum(m[CORE])
        peak = sc[10, 10] - np.nanmedian(sc[SKY])
        if not lo < peak < hi:
            continue
        if amp <= 0 or m[10, 10] < 0.45 * peak:
            counts["unmodeled"] += 1
            continue
        g = np.nan_to_num(np.maximum(m, 0)) * np.exp(-(RAD**2) / (2 * 1.5**2))
        cx, cy = 1.45 * np.array([(g * XX).sum(), (g * YY).sum()]) / g.sum()
        if max(abs(cx), abs(cy)) > 0.85:
            counts["shape"] += 1
            continue
        near = [i2 for i2 in tree.query_ball_point([x, y], 10) if i2 != i]
        crowd = any(
            val[n] > val[i] * (0.15 if np.hypot(xx[n] - x, yy[n] - y) < 5 else 0.48)
            for n in near
        )
        if any(abs(p[0] - x) < 21 and abs(p[1] - y) < 21 for p in accepted):
            continue
        sky, noise = sky_plane(r)
        accepted.append(
            (
                x,
                y,
                np.array([sc, m, r - sky, e, sky]),
                [cx, cy, amp, peak, noise],
                bool(crowd),
                peak > mid,
            )
        )
    counts["used"] = len(accepted)
    return accepted, counts


def run(filt, data_dir, positions, out, partial=False):
    ims, lab, _ = extract(filt, [data_dir], positions)
    models = list(ims[:, 1])
    resids = list(ims[:, 2])
    labels = list(lab)
    nref = len(lab)
    tests = []
    footprints = []
    for obs in CENTERS:
        stem = f"jw10678-o{obs}_t001_nircam_clear-{filt.lower()}-merged"
        with (
            fits.open(data_dir / (stem + "_i2d.fits")) as sf,
            fits.open(
                data_dir
                / (
                    stem
                    + "_resbgsub_hybpsf_m7_daophot_basic_mergedcat_residual_i2d.fits"
                )
            ) as rf,
        ):
            w = WCS(sf["SCI"].header).celestial
            coords, half = locations(sf["SCI"].data, w, obs, filt)
            for patch, (x0, y0) in enumerate(coords):
                nearby, counts = sources(
                    sf["SCI"].data,
                    rf["SCI"].data,
                    sf["ERR"].data,
                    x0,
                    y0,
                    half,
                    filt,
                    10678 + int(obs) + patch,
                    partial=partial,
                )
                footprints.append(
                    dict(obs=obs, patch=patch, x=x0, y=y0, halfsize=half, **counts)
                )
                for x, y, arr, pars, crowd, high in nearby:
                    x += x0 - half
                    y += y0 - half
                    ra, dec = w.pixel_to_world_values(x, y)
                    tests.append(
                        (len(labels), obs, patch, x, y, ra, dec, arr, pars, crowd, high)
                    )
                    labels.append([int(obs), patch, x, y, *pars, 1])
                    models.append(arr[1])
                    resids.append(arr[2])
    models = np.array(models)
    resids = np.array(resids)
    labels = np.array(labels)
    labels[:, 7] = models[:, 10, 10]
    if partial:
        # Complete the rendered template for interpolation using disjoint calibrated
        # peers. Missing science and residual samples stay masked in every fit.
        for i in range(nref, len(labels)):
            ref = np.flatnonzero(labels[:nref, 0] == labels[i, 0])
            target = models[i] / labels[i, 7]
            ref_psfs = models[ref] / labels[ref, 7, None, None]
            dist = np.nanmean((target[CORE] - ref_psfs[:, CORE]) ** 2, axis=1)
            dist += 0.015 * np.log(labels[ref, 7] / labels[i, 7]) ** 2
            nearest = ref_psfs[np.argsort(dist)[:20]]
            models[i] = np.where(
                np.isfinite(target),
                models[i],
                np.median(nearest, axis=0) * labels[i, 7],
            )
    features = peer_features(models, labels)
    rows = []
    stamps = []
    for i, obs, patch, x, y, ra, dec, arr, pars, crowd, high in tests:
        sc, m, r, err, sky = arr
        peak = m[10, 10]
        ref = np.flatnonzero(labels[:nref, 0] == int(obs))
        assert np.all(
            (np.abs(labels[ref, 2] - x) > 64) | (np.abs(labels[ref, 3] - y) > 64)
        )
        design = source_design(filt, ref, resids, models, features, i, labels, err)
        z = r / peak
        valid = np.isfinite(z + err)
        full = r - peak * predict(z, design, valid)
        adaptive_full = r - peak * predict(z, design, valid, adaptive=True)
        cv = r.copy()
        adaptive = r.copy()
        for k in range(4):
            test = FOLDS == k
            cv[test] -= peak * predict(z, design, valid & ~test)[test]
            adaptive[test] -= (
                peak * predict(z, design, valid & ~test, adaptive=True)[test]
            )
        core3 = (abs(XX) <= 1) & (abs(YY) <= 1)
        guard = (abs(XX) <= 2) & (abs(YY) <= 2)
        guarded = r - peak * predict(z, design, valid & ~guard)
        ag = r - peak * predict(z, design, valid & ~guard, adaptive=True)
        row = {
            "filt": filt,
            "obs": obs,
            "patch": patch,
            "x": x,
            "y": y,
            "ra": ra,
            "dec": dec,
            "crowded": int(crowd),
            "above_range": int(high),
            "peak": pars[3],
            "render_peak": peak,
            "noise": pars[4],
            "nref": len(ref),
            "measured_core_pixels": int(valid[CORE].sum()),
            "formal_core": np.sqrt(np.nanmean(err[CORE] ** 2)),
        }
        for name, a in [
            ("m7", r),
            ("cv", cv),
            ("full", full),
            ("adaptive", adaptive),
            ("guard", guarded),
            ("adaptive_full", adaptive_full),
            ("adaptive_guard", ag),
        ]:
            for zone, mask in [("core", CORE), ("ring", RING), ("center", core3)]:
                row[name + "_" + zone] = np.sqrt(np.nanmean(a[mask] ** 2))
        rows.append(row)
        stamps.append(
            [
                sc,
                r + sky,
                sky,
                full + sky,
                cv + sky,
                adaptive_full + sky,
                adaptive + sky,
            ]
        )
    kind = "partial" if partial else "blind"
    for name, records in [(kind, rows), ("areas", footprints)]:
        with (out / f"{filt}_{name}.csv").open("w") as f:
            w = csv.DictWriter(f, fieldnames=records[0])
            w.writeheader()
            w.writerows(records)
    cubes = np.asarray(stamps, dtype="f4").transpose(1, 0, 2, 3)
    hdus = [fits.PrimaryHDU(), fits.BinTableHDU(Table(rows=rows), name="TARGETS")]
    for name, cube in zip(
        ["SCI", "M7", "SKY", "PRODUCT", "WITHHELD", "ADAPT_ALL", "ADAPT_CV"], cubes
    ):
        h = fits.ImageHDU(cube, name=name)
        h.header["BUNIT"] = "MJy/sr"
        hdus.append(h)
    fits.HDUList(hdus).writeto(
        out / f"{filt}_{kind}.fits", overwrite=True, checksum=True
    )
    print(filt, len(rows), len(footprints), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument(
        "--positions",
        type=Path,
        default=None,
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--filter", choices=["F212N", "F480M"], required=True)
    p.add_argument(
        "--partial-stamps",
        action="store_true",
        help="Evaluate only stamps with missing values and an observable core.",
    )
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    run(a.filter, a.data_dir, a.positions, a.out, partial=a.partial_stamps)
