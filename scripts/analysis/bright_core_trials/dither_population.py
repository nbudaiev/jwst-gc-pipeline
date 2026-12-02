"""Native detector PSF trials using six independent 10678 observations of each star.

Run "extract" once per visit/detector, then "compare". All coordinates are
zero based. Input CAL files are public STScI products. The core grid must match
the detector/filter. The comparison leaves the entire target exposure out of
position, flux and intrinsic shape estimation. Calibration stars are disjoint.
"""

import argparse
import csv
import warnings
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS, FITSFixedWarning
from scipy import ndimage
from scipy.interpolate import RectBivariateSpline
from scipy.spatial import cKDTree

warnings.filterwarnings("ignore", category=FITSFixedWarning)
Y, X = np.mgrid[-8:9, -8:9].astype(float)
R = np.hypot(X, Y)
INNER = R <= 3
RING = (R > 3) & (R <= 7)
OUTER = (R >= 6) & (R < 8)
PLANE = np.stack((np.ones_like(X), X / 8, Y / 8), axis=-1)


class CoreGrid:
    def __init__(self, path):
        with fits.open(path) as h:
            self.x, self.y = h["NODE_X"].data.copy(), h["NODE_Y"].data.copy()
            data = h[0].data
            self.data = data.reshape(len(self.y), len(self.x), *data.shape[-2:]).astype(
                float
            )
            k = np.arange(data.shape[-1]) - (data.shape[-1] - 1) / 2
            self.axis = k / 4

    def spline(self, x, y):
        a = np.clip(np.interp(x, self.x, np.arange(len(self.x))), 0, len(self.x) - 1)
        b = np.clip(np.interp(y, self.y, np.arange(len(self.y))), 0, len(self.y) - 1)
        i, j = min(int(a), len(self.x) - 2), min(int(b), len(self.y) - 2)
        dx, dy = a - i, b - j
        data = (1 - dy) * (
            (1 - dx) * self.data[j, i] + dx * self.data[j, i + 1]
        ) + dy * ((1 - dx) * self.data[j + 1, i] + dx * self.data[j + 1, i + 1])
        return RectBivariateSpline(self.axis, self.axis, data)


def candidates(data, err, good, filt):
    cut = 1900 if filt == "F212N" else 85
    bright = 10500 if filt == "F212N" else 390
    safe = np.where(good, data, -np.inf)
    y, x = np.where((safe == ndimage.maximum_filter(safe, 5)) & (safe > cut))
    use = (x > 15) & (x < 2032) & (y > 15) & (y < 2032)
    xy = np.c_[x[use], y[use]]
    tree = cKDTree(xy)
    rng = np.random.default_rng(10678)
    accepted = []
    for x, y in xy:
        box = data[y - 8 : y + 9, x - 8 : x + 9]
        if np.count_nonzero(np.isfinite(box[OUTER])) < 35:
            continue
        peak = box[8, 8] - np.nanmedian(box[OUTER])
        if peak < cut or peak / err[y, x] < 24:
            continue
        if not good[y - 2 : y + 3, x - 2 : x + 3].all():
            continue
        others = xy[tree.query_ball_point((x, y), 7)]
        if any(
            (u != x or v != y) and data[v, u] - np.nanmedian(box[OUTER]) > 0.23 * peak
            for u, v in others
        ):
            continue
        accepted.append([x, y, peak])
    stars = np.array(accepted)
    groups = np.digitize(stars[:, 2], [bright * 0.55, bright, bright * 2, bright * 4])
    return np.vstack(
        [
            stars[
                rng.choice(
                    np.flatnonzero(groups == i),
                    min(120, (groups == i).sum()),
                    replace=False,
                )
            ]
            for i in np.unique(groups)
        ]
    )


def plane(data, valid):
    good = valid & OUTER
    if good.sum() < 26:
        return None
    for _ in range(3):
        if good.sum() < 12:
            break
        coef = np.linalg.lstsq(PLANE[good], data[good], rcond=None)[0]
        diff = data - PLANE @ coef
        med = np.median(diff[good])
        noise = max(0.01, 1.4826 * np.median(abs(diff[good] - med)))
        good = valid & OUTER & (abs(diff - med) < 3 * noise)
    return PLANE @ coef, noise


def template(spline, dx, dy):
    u, v = X - dx, Y - dy
    p = spline.ev(v, u)
    gx = spline.ev(v, u, dy=1)
    gy = spline.ev(v, u, dx=1)
    return p, gx, gy


def modes(p, gx, gy, dx, dy):
    u, v = X - dx, Y - dy
    return np.stack(
        (-(2 * p + u * gx + v * gy), v * gy - u * gx, -v * gx - u * gy), axis=-1
    )


def fit(data, err, valid, spline, noise):
    # Fit the source plus a plane; distant peaks get low influence.
    use = valid & (R <= 7)
    dx, dy = 0.0, 0.0
    amp = data[8, 8] / spline.ev(0, 0)
    weights = 1 / np.hypot(err, 0.35 * noise)
    for _ in range(6):
        p, gx, gy = template(spline, dx, dy)
        diff = data - amp * p
        weight = (
            weights * np.minimum(1, 3 / np.maximum(np.abs(diff) * weights, 1e-4)) ** 0.5
        )[use]
        design = np.stack((p, -gx, -gy, *PLANE.transpose(2, 0, 1)), axis=-1)
        c = np.linalg.lstsq(
            design[use] * weight[:, None], data[use] * weight, rcond=None
        )[0]
        amp = c[0]
        if amp <= 0:
            return None
        step = np.clip(c[1:3] / amp, -0.35, 0.35)
        dx, dy = np.clip([dx + step[0], dy + step[1]], -0.85, 0.85)
        if np.max(abs(step)) < 0.001:
            break
    return np.array([dx, dy, amp])


def extract(args):
    files = sorted(args.cal.glob(f"jw10678{args.obs}001_02101_*_{args.det}_cal.fits"))
    if len(files) != 6:
        raise ValueError(f"Expected six dithers, found {len(files)}")
    filt = "F212N" if args.det == "nrcb2" else "F480M"
    grid = CoreGrid(args.grid)
    for e, path in enumerate(files):
        with fits.open(path, memmap=False) as h:
            raw = h["SCI"].data
            sigma = h["ERR"].data
            mask = np.isfinite(raw + sigma) & (sigma > 0) & ((h["DQ"].data & 3) == 0)
            w = WCS(h["SCI"].header).celestial
            if e == 0:
                stars = candidates(raw, sigma, mask, filt)
                rng = np.random.default_rng(4285)
                training = rng.random(len(stars)) < 0.6
                wref = w
                coords = w.pixel_to_world_values(stars[:, 0], stars[:, 1])
                n = len(stars)
                data, err = (
                    np.full((6, n, *R.shape), np.nan, np.float32) for _ in range(2)
                )
                params = np.full((6, n, 8), np.nan)
            px, py = w.world_to_pixel_values(*coords)
            for j, (u, v) in enumerate(zip(px, py)):
                x, y = round(u), round(v)
                if min(x, y, 2047 - x, 2047 - y) < 12:
                    continue
                search = raw[y - 3 : y + 4, x - 3 : x + 4]
                if not np.any(np.isfinite(search)):
                    continue
                iy, ix = np.unravel_index(np.nanargmax(search), search.shape)
                x += ix - 3
                y += iy - 3
                s = np.s_[y - 8 : y + 9, x - 8 : x + 9]
                valid = mask[s]
                if not valid[INNER].all() or valid[R <= 7].mean() < 0.95:
                    continue
                sky = plane(raw[s], valid)
                if sky is None:
                    continue
                bg, noise = sky
                a = raw[s] - bg
                if not (0.20 * stars[j, 2] < a[8, 8] < 3.8 * stars[j, 2]):
                    continue
                spline = grid.spline(x, y)
                f = fit(a, sigma[s], valid, spline, noise)
                if f is None:
                    continue
                dx, dy, amp = f
                rx, ry = wref.world_to_pixel_values(
                    *w.pixel_to_world_values(x + dx, y + dy)
                )
                params[e, j] = [x, y, dx, dy, amp, rx, ry, noise]
                data[e, j] = np.where(valid, a, np.nan)
                err[e, j] = np.where(valid, sigma[s], np.nan)
        print(e + 1, np.isfinite(params[e, :, 0]).sum(), flush=True)
    # Local Jacobians map offsets in reference detector pixels to each native frame.
    jac = np.empty((6, len(stars), 2, 2))
    for e, path in enumerate(files):
        w = WCS(fits.getheader(path, "SCI")).celestial
        for k in range(2):
            xx, yy = w.world_to_pixel_values(
                *wref.pixel_to_world_values(
                    stars[:, 0] + (k == 0), stars[:, 1] + (k == 1)
                )
            )
            bx, by = w.world_to_pixel_values(*coords)
            jac[e, :, :, k] = np.stack([xx - bx, yy - by], axis=-1)
    args.out.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        args.out / f"{args.obs}_{filt}.npz",
        stars=stars,
        train=training,
        data=data,
        err=err,
        params=params,
        jac=jac,
    )


def astrom_basis(x, y):
    a = (x - 1024) / 1024
    b = (y - 1024) / 1024
    return np.column_stack((np.ones_like(x), a, b, a * b, a * a, b * b))


def robust_surface(design, values, use, floor):
    for _ in range(4):
        coef = np.linalg.lstsq(design[use], values[use], rcond=None)[0]
        d = values - design @ coef
        scale = np.maximum(
            floor, 1.4826 * np.median(abs(d[use] - np.median(d[use], axis=0)), axis=0)
        )
        use = use & np.all(abs(d) < 4 * scale, axis=1)
    return design @ coef


def positions(params, train, stars):
    design = astrom_basis(stars[:, 0], stars[:, 1])
    values = params[:, :, [5, 6, 4]].copy()
    values[:, :, :2] -= stars[None, :, :2]
    with np.errstate(invalid="ignore", divide="ignore"):
        values[:, :, 2] = np.log(values[:, :, 2])
    delta = np.zeros_like(values)
    for e in range(1, len(params)):
        good = train & np.isfinite(values[e, :, 0] + values[0, :, 0])
        delta[e] = robust_surface(
            design, values[e] - values[0], good, np.array([0.03, 0.03, 0.015])
        )
    clean = values - delta
    estimate = np.empty_like(clean)
    for e in range(6):
        estimate[e] = np.nanmedian(np.delete(clean, e, axis=0), axis=0) + delta[e]
    return estimate - values


def empirical(query, features, refs, rr):
    """Predict a normalized detector residual conditional on phase, position and flux."""
    diff = features[refs] - features[query]
    distance = np.linalg.norm(diff / np.array([0.30, 0.30, 0.8, 0.8, 0.85]), axis=1)
    k = min(80, len(refs))
    sel = np.argpartition(distance, k - 1)[:k]
    weights = np.exp(
        -0.5 * (distance[sel] / max(0.35, np.max(distance[sel]) * 0.6)) ** 2
    )
    # Fit first derivatives with respect to phase, position and log flux. No target pixels.
    design = np.column_stack([np.ones(k), diff[sel]])
    w = design.T * weights
    gram = w @ design + np.diag([0.01, 0.15, 0.15, 1.0, 1.0, 1.0])
    vals = rr[refs[sel]].copy()
    med = np.nanmedian(vals, axis=0)
    scale = np.maximum(0.001, 1.4826 * np.nanmedian(abs(vals - med), axis=0))
    vals = np.nan_to_num(np.clip(vals, med - 3 * scale, med + 3 * scale))
    return (np.linalg.solve(gram, w)[0] @ vals.reshape(k, -1)).reshape(R.shape)


def shape_fit(resid, basis, err, noise):
    good = (R <= 5) & np.isfinite(resid + err)
    wt = 1 / np.hypot(err[good], noise)
    a = basis[good] * wt[:, None]
    b = resid[good] * wt
    return np.clip(np.linalg.solve(a.T @ a + np.eye(3) / 0.04**2, a.T @ b), -0.10, 0.10)


def compare(args):
    filt = "F212N" if args.det == "nrcb2" else "F480M"
    key = f"{args.obs}_{filt}"
    ds = np.load(args.out / f"{key}.npz")
    stars, train, data, err, par, jac = [
        ds[k] for k in ("stars", "train", "data", "err", "params", "jac")
    ]
    grid = CoreGrid(args.grid)
    dp = positions(par, train, stars)
    ok = np.isfinite(par[:, :, 0] + dp[:, :, 0]) & (
        np.isfinite(par[:, :, 0]).sum(axis=0) >= 2
    )
    pp = np.zeros_like(data)
    free = np.zeros_like(data)
    shape = np.zeros((*data.shape, 3), np.float32)
    free_shape = np.zeros_like(shape)
    flux = par[:, :, 4] * np.exp(dp[:, :, 2])
    feat = np.zeros((*par.shape[:2], 5))
    for e, j in zip(*np.where(ok)):
        x, y, dx, dy, amp, _rx, _ry, _noise = par[e, j]
        spline = grid.spline(x, y)
        sx, sy = np.array([dx, dy]) + jac[e, j] @ dp[e, j, :2]
        p, gx, gy = template(spline, sx, sy)
        pp[e, j] = p * flux[e, j]
        p0, gx0, gy0 = template(spline, dx, dy)
        free[e, j] = p0 * amp
        free_shape[e, j] = modes(p0, gx0, gy0, dx, dy) * amp
        shape[e, j] = modes(p, gx, gy, sx, sy) * flux[e, j]
        feat[e, j] = [sx, sy, x / 1024, y / 1024, np.log(flux[e, j])]
    own_feat = feat.copy()
    own_feat[:, :, :2] = par[:, :, 2:4]
    own_feat[:, :, 4] = np.log(par[:, :, 4])
    own_residuals = (data - free) / par[:, :, 4, None, None]
    rr = (data - pp) / flux[:, :, None, None]
    means = np.zeros_like(data)
    pooled = np.zeros_like(data)
    cf = np.full((*par.shape[:2], 3), np.nan)
    for e in range(6):
        refs = np.where(ok[e] & train)[0]
        for j in np.where(ok[e])[0]:
            ms = (
                empirical(j, feat[e], refs[refs != j], rr[e])
                * flux[e, j]
                * np.clip(7 - R, 0, 1)
            )
            means[e, j] = ms
            fflat = feat.reshape(-1, 5)
            poolref = np.flatnonzero(
                (ok & train[None, :] & (np.arange(len(stars))[None, :] != j)).ravel()
            )
            pooled[e, j] = (
                empirical(e * len(stars) + j, fflat, poolref, rr.reshape(-1, *R.shape))
                * flux[e, j]
                * np.clip(7 - R, 0, 1)
            )
            # Derive the transferable latent shape only from this individual
            # exposure and independent calibration stars. A cross-dither forced
            # model here would leak the validation exposure into the prior.
            own_mean = (
                empirical(j, own_feat[e], refs[refs != j], own_residuals[e])
                * par[e, j, 4]
                * np.clip(7 - R, 0, 1)
            )
            cf[e, j] = shape_fit(
                data[e, j] - free[e, j] - own_mean,
                free_shape[e, j],
                err[e, j],
                par[e, j, 7],
            )
    rows = []
    residsets = []
    for j in np.where(~train & (ok.sum(axis=0) >= 3))[0]:
        for e in np.where(ok[:, j])[0]:
            r0 = data[e, j] - pp[e, j]
            r1 = r0 - means[e, j]
            latent = np.nanmedian(np.delete(cf[:, j], e, axis=0), axis=0)
            r2 = r1 - shape[e, j] @ latent
            rfree = data[e, j] - free[e, j]
            row = {
                "obs": args.obs,
                "filt": filt,
                "source": j,
                "exposure": e + 1,
                "x": stars[j, 0],
                "y": stars[j, 1],
                "peak": stars[j, 2],
                "n": ok[:, j].sum(),
                "sky": par[e, j, 7],
                "poserr": np.linalg.norm(dp[e, j, :2]),
                "fluxerr": np.expm1(dp[e, j, 2]),
            }
            for label, a in [
                ("fixed", r0),
                ("framefit", rfree),
                ("peers", r1),
                ("transfer", r2),
                ("pooled", r0 - pooled[e, j]),
            ]:
                for name, mask in [("core", INNER), ("ring", RING)]:
                    row[label + "_" + name] = np.sqrt(np.nanmean(a[mask] ** 2))
            row["err_core"] = np.sqrt(np.nanmean(err[e, j][INNER] ** 2))
            rows.append(row)
            residsets.append([data[e, j], r0, rfree, r1, r2])
    with (args.out / f"{key}_scores.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    np.savez_compressed(
        args.out / f"{key}_resids.npz", resid=np.asarray(residsets).astype(np.float32)
    )
    np.savez_compressed(
        args.out / f"{key}_pred.npz", dp=dp, flux=flux, valid=ok, base=pp, pooled=pooled
    )
    print(key, len(rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["extract", "compare"])
    p.add_argument("--cal", type=Path, required=True)
    p.add_argument("--grid", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--obs", choices=["068", "118", "135"], required=True)
    p.add_argument("--det", choices=["nrcb2", "nrcblong"], required=True)
    a = p.parse_args()
    (extract if a.action == "extract" else compare)(a)
