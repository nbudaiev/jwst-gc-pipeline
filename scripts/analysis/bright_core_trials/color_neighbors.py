"""Use the higher-resolution F212N rendering to protect nearby F480M sources."""

import argparse
import csv
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scene_data import extract
from scene_model import (
    CORE,
    FOLDS,
    RING,
    XX,
    YY,
    ZONE,
    peer_features,
    predict,
    source_design,
)
from scipy import ndimage


def nearby(ra, dec, sw, lw):
    w, science, m7, errs = sw
    x0, y0 = np.rint(w.world_to_pixel_values(ra, dec)).astype(int)
    ny, nx = science.shape
    if min(x0, y0, nx - x0, ny - y0) < 20:
        return []
    sl = np.s_[y0 - 18 : y0 + 19, x0 - 18 : x0 + 19]
    image = science[sl] - m7[sl]
    err = errs[sl]
    if np.isfinite(image).sum() < 150:
        return []
    safe = np.nan_to_num(image, nan=-1e20)
    floor = np.nanmedian(image)
    y, x = np.where(
        (safe == ndimage.maximum_filter(safe, 3))
        & (safe > floor + 8 * err)
        & (safe > floor + 100)
    )
    loc = []
    u, v = lw.world_to_pixel_values(ra, dec)
    for j in np.argsort(safe[y, x])[::-1]:
        i, k = x[j], y[j]
        if min(i, k, 36 - i, 36 - k) < 2:
            continue
        cut = safe[k - 1 : k + 2, i - 1 : i + 2]
        wt = np.maximum(cut - np.nanmedian(cut), 0)
        if wt.sum() <= 0:
            continue
        a, b = np.mgrid[-1:2, -1:2]
        px = x0 - 18 + i + (b * wt).sum() / wt.sum()
        py = y0 - 18 + k + (a * wt).sum() / wt.sum()
        xx, yy = lw.world_to_pixel_values(*w.pixel_to_world_values(px, py))
        dx, dy = xx - u, yy - v
        if 1.5 <= np.hypot(dx, dy) <= 6 and all(
            np.hypot(dx - z[0], dy - z[1]) > 1 for z in loc
        ):
            loc.append((dx, dy))
        if len(loc) == 3:
            break
    return loc


def protect(design, xy):
    m, b, err, nuis, psf = design
    if not xy:
        return design
    # Shift from the effective phase of the reference PSF to companion coordinates.
    gu = np.maximum(psf, 0) * np.exp(-(XX**2 + YY**2) / (2 * 1.5**2))
    sx, sy = 1.45 * np.array([(gu * XX).sum(), (gu * YY).sum()]) / gu.sum()
    extra = [
        ndimage.shift(psf, (dy - sy, dx - sx), order=3, mode="nearest")[ZONE] * 0.35
        for dx, dy in xy
    ]
    return m, b, err, np.column_stack([nuis, *extra]), psf


def run(directory, coords, out):
    ims, labels, aux = extract("F480M", [directory], coords)
    _raw, model, res, err, _, _ = ims.transpose(1, 0, 2, 3)
    fitlabels = labels.copy()
    fitlabels[:, 7] = model[:, 10, 10]
    features = peer_features(model, fitlabels)
    rows = []
    with ExitStack() as es:
        maps = {}
        for obs in (68, 118, 135):
            path = f"jw10678-o{obs:03}_t001_nircam_clear-"
            sh = es.enter_context(
                fits.open(directory / (path + "f212n-merged_i2d.fits"))
            )
            rh = es.enter_context(
                fits.open(
                    directory
                    / (
                        path
                        + "f212n-merged_resbgsub_hybpsf_m7_daophot_basic_mergedcat_residual_i2d.fits"
                    )
                )
            )
            lh = es.enter_context(
                fits.open(directory / (path + "f480m-merged_i2d.fits"))
            )
            maps[obs] = (
                (
                    WCS(sh["SCI"].header).celestial,
                    sh["SCI"].data,
                    rh["SCI"].data,
                    sh["ERR"].data,
                ),
                WCS(lh["SCI"].header).celestial,
            )
        for i in np.flatnonzero(labels[:, -1]):
            obs, _patch, x, y, cx, cy, amp, _peak, _noise, _ = labels[i]
            sw, lw = maps[int(obs)]
            xy = nearby(*aux[i, :2], sw, lw)
            ref = np.flatnonzero(
                (labels[:, 0] == obs)
                & ((abs(labels[:, 2] - x) > 64) | (abs(labels[:, 3] - y) > 64))
            )
            fit = source_design(
                "F480M", ref, res, model, features, i, fitlabels, err[i]
            )
            design = protect(fit, xy)
            scale = fitlabels[i, 7]
            z = res[i] / scale
            row = {
                "obs": int(obs),
                "x": int(x),
                "y": int(y),
                "n_neighbors": len(xy),
                "nearest": min([np.hypot(*q) for q in xy], default=np.nan),
            }
            for key, g in [("baseline", fit), ("sw", design)]:
                cp = z.copy()
                for k in range(4):
                    test = FOLDS == k
                    cp[test] -= predict(z, g, ~test, adaptive=True)[test]
                for name, mask in [("core", CORE), ("ring", RING)]:
                    row[key + "_" + name] = np.sqrt(np.mean(cp[mask] ** 2)) * scale
            # Differential injection at a known position. The prior uses a deliberately
            # imperfect external position and a different, independently estimated PSF.
            refs = np.flatnonzero(labels[:, 0] != obs)
            sel = refs[
                np.argsort(
                    np.linalg.norm(features[refs, 1:3] - features[i, 1:3], axis=1)
                )[:30]
            ]
            alt = np.median(model[sel] / fitlabels[sel, 7, None, None], axis=0)
            alt = ndimage.gaussian_filter(alt, 0.42)
            rng = np.random.default_rng([10678, int(obs), int(x), int(y)])
            for sep in (2, 3, 5):
                th = rng.uniform(0, 2 * np.pi)
                dx, dy = sep * np.cos(th), sep * np.sin(th)
                inj = (
                    0.03
                    * amp
                    / scale
                    * ndimage.shift(alt, (dy, dx), order=3, mode="nearest")
                    / alt[CORE].sum()
                )
                ap = np.hypot(XX - dx - cx, YY - dy - cy) <= 2.5
                coord = (dx + cx + rng.normal(0, 0.15), dy + cy + rng.normal(0, 0.15))
                g = protect(design, [coord])
                full = np.full_like(XX, True, dtype=bool)
                for name, fit_design in [("unspecified", design), ("known", g)]:
                    reply = predict(z + inj, fit_design, full, adaptive=True) - predict(
                        z, fit_design, full, adaptive=True
                    )
                    row[f"{name}_t{sep}"] = np.sum(((inj - reply) * inj)[ap]) / np.sum(
                        inj[ap] ** 2
                    )
            rows.append(row)
    out.mkdir(exist_ok=True, parents=True)
    with (out / "F480M_color_neighbors.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--positions", type=Path, default=None)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    run(args.data_dir, args.positions, args.out)
