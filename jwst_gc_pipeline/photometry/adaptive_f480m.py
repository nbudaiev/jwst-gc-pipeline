"""Field-calibrated F480M bright-core rendering on an aligned data/residual coadd."""

from contextlib import nullcontext
from pathlib import Path
import shutil
from uuid import uuid4

import numpy as np
from astropy import units as u
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS
from scipy.ndimage import maximum_filter
from scipy.spatial import cKDTree

try:
    from threadpoolctl import threadpool_limits
except ImportError:
    threadpool_limits = None

from jwst_gc_pipeline.atomic_io import atomic_write
from .bright_scene import (
    CORE,
    FOLDS,
    RAD,
    RING,
    SKY,
    XX,
    YY,
    peer_features,
    predict,
    sky_plane,
    source_design,
)

_WEIGHT = np.exp(-(RAD**2) / (2 * 1.5**2))
_DTYPE = [
    ("x", "i4"),
    ("y", "i4"),
    ("peak", "f4"),
    ("core_before", "f4"),
    ("core_after", "f4"),
    ("ring_before", "f4"),
    ("ring_after", "f4"),
    ("core_heldout", "f4"),
    ("crowded", "?"),
]


def _scene_inputs(science, residual, error):
    """Use complete stamps. Select donors without nearby competing peaks and require
    spatially distinct targets wherever the 4.75-pixel correction supports would overlap.
    """
    valid = (
        np.isfinite(science) & np.isfinite(residual) & np.isfinite(error) & (error > 0)
    )
    safe = np.where(valid, science, -np.inf)
    peaks = valid & (safe == maximum_filter(safe, 3))
    peaks[:10] = peaks[-10:] = False
    peaks[:, :10] = peaks[:, -10:] = False
    # A local sky is measured at each star. The low preliminary threshold
    # accounts for field-scale gradients while avoiding expensive noise stamps.
    sampled = safe[::16, ::16]
    sampled = sampled[np.isfinite(sampled)]
    if not len(sampled):
        return None
    floor = np.percentile(sampled, 1)
    yy, xx = np.nonzero(peaks & (safe > floor + 15) & (safe > floor + 5 * error))
    if not len(xx):
        return None
    coords = np.column_stack((xx, yy))
    rough = safe[yy, xx] - floor
    tree = cKDTree(coords)
    ordered = np.argsort(-rough, kind="stable")
    models, residuals, labels, donors, targets, crowds = [], [], [], [], [], []
    used = np.zeros(science.shape, dtype=bool)
    faint_counts = {}
    for idx in ordered:
        x, y = coords[idx]
        if rough[idx] <= 45:
            break
        box = np.s_[y - 10 : y + 11, x - 10 : x + 11]
        if not valid[box].all():
            continue
        stamp = science[box]
        peak = stamp[10, 10] - np.median(stamp[SKY])
        if not 45 < peak < 15000:
            continue
        cell = (x // 192, y // 192)
        if peak <= 390 and faint_counts.get(cell, 0) >= 8:
            continue
        r = residual[box]
        m = stamp - r
        m = m - np.median(m[SKY])
        norm = m[10, 10]
        if m[CORE].sum() <= 0 or norm < 0.45 * peak:
            continue
        g = np.maximum(m, 0) * _WEIGHT
        cx, cy = 1.45 * np.array([(g * XX).sum(), (g * YY).sum()]) / g.sum()
        if max(abs(cx), abs(cy)) > 0.85:
            continue
        near = np.asarray(tree.query_ball_point(coords[idx], 10))
        near = near[near != idx]
        dist = np.hypot(xx[near] - x, yy[near] - y)
        crowded = bool(
            np.any(rough[near] > rough[idx] * np.where(dist < 5, 0.15, 0.48))
        )
        target = peak > 390 and not used[y, x]
        if not target and (crowded or peak >= 4000):
            continue
        sky, noise = sky_plane(r)
        donor = not crowded and peak < 4000 and peak / max(noise, error[y, x]) >= 25
        if not (target or donor):
            continue
        if target:
            # Two permitted profiles have disjoint support on the output image.
            used[box] |= RAD < 9.5
        elif peak <= 390:
            faint_counts[cell] = faint_counts.get(cell, 0) + 1
        models.append(m)
        residuals.append(r - sky)
        labels.append([0, 0, x, y, cx, cy, peak, norm, noise])
        donors.append(donor)
        targets.append(target)
        crowds.append(crowded)
    if not labels:
        return None
    return (
        np.array(models, dtype="f4"),
        np.array(residuals, dtype="f4"),
        np.array(labels),
        np.asarray(donors),
        np.flatnonzero(targets),
        np.array(crowds),
    )


def measure_corrections(science, residual, error, *, validate=False, terminal=False):
    """Return rows and additive 9×9 model corrections in MJy/sr, on the original grid."""
    taper = np.clip(3 - RAD, 0, 1)
    taper = taper**2 * (3 - 2 * taper)
    scenes = _scene_inputs(science, residual, error)
    rows, patches = [], []
    if scenes is not None:
        models, resids, labels, donors, targets, crowds = scenes
        features = peer_features(models, labels)
        print(
            f"F480M adaptive: {len(targets)} bright targets, {donors.sum()} calibration stars",
            flush=True,
        )
        # Small SVDs perform poorly when each star starts its own BLAS thread pool.
        with (
            threadpool_limits(limits=1, user_api="blas")
            if threadpool_limits
            else nullcontext()
        ):
            for i in targets:
                x, y = labels[i, 2:4].astype(int)
                ref = np.flatnonzero(
                    donors
                    & ((abs(labels[:, 2] - x) > 64) | (abs(labels[:, 3] - y) > 64))
                )
                if len(ref) < 12:
                    continue
                err = error[y - 10 : y + 11, x - 10 : x + 11]
                design = source_design(
                    "F480M", ref, resids, models, features, i, labels, err
                )
                peak = labels[i, 7]
                r = resids[i]
                z = r / peak
                valid = np.ones(r.shape, dtype=bool)
                model_add = peak * predict(z, design, valid, adaptive=True)
                if terminal:
                    model_add = model_add * taper
                after = r - model_add
                heldout = np.nan
                if validate:
                    cv = r.copy()
                    for fold in range(4):
                        test = FOLDS == fold
                        pred = peak * predict(z, design, ~test, adaptive=True)
                        if terminal:
                            pred = pred * taper
                        cv[test] -= pred[test]
                    heldout = np.sqrt(np.mean(cv[CORE] ** 2))
                rows.append(
                    (
                        x,
                        y,
                        labels[i, 6],
                        np.sqrt(np.mean(r[CORE] ** 2)),
                        np.sqrt(np.mean(after[CORE] ** 2)),
                        np.sqrt(np.mean(r[RING] ** 2)),
                        np.sqrt(np.mean(after[RING] ** 2)),
                        heldout,
                        crowds[i],
                    )
                )
                patches.append(model_add[6:15, 6:15])
    return Table(np.array(rows, dtype=_DTYPE)), np.asarray(patches, dtype="f4").reshape(
        -1, 9, 9
    )


def _check_grid(first, second):
    if first.shape != second.shape:
        raise ValueError(
            f"F480M data and render shapes disagree: {first.shape} vs {second.shape}"
        )
    w1, w2 = (WCS(v.header).celestial for v in (first, second))
    h, w = first.shape
    x = np.array([0, 0, w - 1, w - 1, w // 2])
    y = np.array([0, h - 1, 0, h - 1, h // 2])
    xa, ya = w2.world_to_pixel_values(*w1.pixel_to_world_values(x, y))
    if not np.all(np.hypot(xa - x, ya - y) < 0.01):
        raise ValueError("F480M data and render WCS differ by more than 0.01 pixel")


def _publish(source, output, rows, patches, sign, audit_id, terminal):
    with atomic_write(str(output)) as tmp:
        shutil.copyfile(source, tmp)
        with fits.open(tmp, mode="update", memmap=True) as hd:
            data = hd["SCI"].data
            add_to_render(data, rows, patches, sign=sign)
            hd[0].header["ADAPTERM"] = (terminal, "Terminal compact F480M rendering")
            hd[0].header["ADAPTF48"] = (True, "Adaptive F480M mosaic core correction")
            hd[0].header["ADAPID"] = (audit_id, "Sparse correction ID")
            hd[0].header["NADAPF48"] = (len(rows), "Number of modeled bright stars")
            hd.flush()


def correct_mosaic(
    science_path,
    residual_path,
    *,
    output_path=None,
    model_path=None,
    validate=False,
    terminal=False,
):
    """Publish the corrected residual plus model if requested; save the applied patches.

    The extraction pipeline regenerates the residual/model pair before calling this
    function. A direct retry on an already-corrected file is rejected.
    """
    output_path = Path(output_path or residual_path)
    audit_path = output_path.with_name(output_path.stem + "_adaptive_stars.fits")
    with fits.open(science_path) as sh, fits.open(residual_path) as rh:
        if rh[0].header.get("ADAPTF48"):
            raise ValueError(f"F480M correction already applied to {residual_path}")
        s, r = sh["SCI"], rh["SCI"]
        _check_grid(s, r)
        for hdu in (s, r):
            if u.Unit(hdu.header.get("BUNIT", "")) != u.MJy / u.sr:
                raise ValueError("F480M calibration requires MJy/sr")
        err = sh["ERR"].data
        rows, patches = measure_corrections(
            s.data, r.data, err, validate=validate, terminal=terminal
        )
        if model_path:
            with fits.open(model_path) as mh:
                _check_grid(s, mh["SCI"])
                if mh[0].header.get("ADAPTF48"):
                    raise ValueError(
                        f"F480M correction already applied to {model_path}"
                    )
    audit_id = uuid4().hex
    primary = fits.PrimaryHDU()
    primary.header["ADAPID"] = audit_id
    with atomic_write(str(audit_path)) as tmp:
        fits.HDUList(
            [
                primary,
                fits.BinTableHDU(rows, name="STARS"),
                fits.ImageHDU(patches, name="MODEL_ADD"),
            ]
        ).writeto(tmp)
    if model_path is not None:
        _publish(model_path, model_path, rows, patches, +1, audit_id, terminal)
    _publish(residual_path, output_path, rows, patches, -1, audit_id, terminal)
    print(f"F480M adaptive: wrote {len(rows)} corrections to {output_path}", flush=True)
    return audit_path


def add_to_render(data, rows, patches, *, sign):
    """Apply sparse model patches on the native coadd pixel grid."""
    for row, patch in zip(rows, patches):
        x, y = int(row["x"]), int(row["y"])
        data[y - 4 : y + 5, x - 4 : x + 5] += sign * patch


def read_correction(product):
    path = Path(product)
    audit = path.with_name(path.stem + "_adaptive_stars.fits")
    product_header = fits.getheader(path, 0)
    with fits.open(audit) as h:
        rows, patches = Table(h["STARS"].data), h["MODEL_ADD"].data
        if (
            h[0].header.get("ADAPID") != product_header.get("ADAPID")
            or len(rows) != product_header.get("NADAPF48")
            or patches.shape != (len(rows), 9, 9)
        ):
            raise ValueError(f"F480M sparse correction does not match {product}")
        return rows, patches.copy()


def preserve_offaxis_seeds(fixed, control, stars, ww):
    """Keep original detections near a corrected primary with ordinary seed de-duplication."""
    from astropy.table import vstack

    previous = control[np.asarray(control["seed_origin"]).astype(str) == "i2d"]
    keep = np.zeros(len(previous), dtype=bool)
    if len(previous) and len(stars):
        pxy = np.column_stack(ww.world_to_pixel(previous["skycoord"]))
        distance, _ = cKDTree(np.c_[stars["x"], stars["y"]]).query(pxy)
        keep = (distance > 2) & (distance <= 10)
        if len(fixed):
            _, sep, _ = previous["skycoord"].match_to_catalog_sky(fixed["skycoord"])
            keep &= sep > fixed.meta["DEDUPMAS"] * u.mas
    fixed["seed_original_residual"] = np.zeros(len(fixed), dtype=bool)
    extra = previous[keep]
    extra["seed_original_residual"] = np.ones(len(extra), dtype=bool)
    fixed.meta["NADSEED"] = len(extra)
    print(
        f"F480M adaptive: restored {len(extra)} off-center original residual seeds",
        flush=True,
    )
    return vstack([fixed, extra], metadata_conflicts="silent") if len(extra) else fixed
