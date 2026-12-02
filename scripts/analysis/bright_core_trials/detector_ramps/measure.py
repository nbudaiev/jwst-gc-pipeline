"""Compare core masking, early-ramp recovery and PSF freedom on independent integrations.

Run after extract.py. Fits the same 19x19 patches and evaluates the other
integration, which was invisible to the fit. A late-saturating pixel can
contribute calibrated group differences measured before saturation. The
reference ePSF uses the NRCB4 field lattice at each dither position.
"""

import csv
import warnings
import numpy as np
from scipy.interpolate import RectBivariateSpline
from astropy.io import fits

warnings.filterwarnings("ignore", category=RuntimeWarning)
from config import HERE, FILTER

with fits.open(next((HERE / "cache").glob("epsf_core*"))) as hd:
    nx, ny = hd["NODE_X"].data.copy(), hd["NODE_Y"].data.copy()
    grid = hd[0].data.reshape(len(ny), len(nx), 97, 97).copy()
g = np.arange(-12, 12.01, 0.25)
Y, X = np.mgrid[-9:10, -9:10]
R = np.hypot(X, Y)
disk = R <= 2.5
ring = (R > 2.5) & (R <= 6)
domain = R <= 8
METHODS = ("masked", "recovered", "early", "shape", "transferred")


def psf_for(x, y):
    i, j = np.interp(x, nx, np.arange(len(nx))), np.interp(y, ny, np.arange(len(ny)))
    a, b = min(int(i), len(nx) - 2), min(int(j), len(ny) - 2)
    u, v = i - a, j - b
    p = (1 - v) * ((1 - u) * grid[b, a] + u * grid[b, a + 1]) + v * (
        (1 - u) * grid[b + 1, a] + u * grid[b + 1, a + 1]
    )
    return RectBivariateSpline(g, g, p)


def solve(im, err, ok, psf, mode="recovered", shape=None):
    use = ok & domain & np.isfinite(im) & np.isfinite(err) & (err > 0)
    if use.sum() < 70 or (use & (R < 5)).sum() < 12:
        return
    # The quiet-sky floor guards against a bright neighbour setting the scale.
    sky = np.nanmedian(im[ring & use])
    peak = np.nanmax(im[disk]) - sky
    noise = np.nanmedian(err[ring & use])
    sigma = np.hypot(err, 0.7 * noise)
    if not np.isfinite(peak) or peak <= 0:
        return
    x = y = 0.0
    wt = np.ones(R.shape)
    for it in range(6):
        xx = X - x
        yy = Y - y
        p = psf.ev(yy, xx)
        dx = psf.ev(yy, xx, dy=1)
        dy = psf.ev(yy, xx, dx=1)
        feats = np.stack(
            [-(2 * p + xx * dx + yy * dy), -(xx * dx - yy * dy), -(xx * dy + yy * dx)],
            axis=-1,
        )
        if shape is not None:
            p = p + feats @ shape
        A = np.stack([p, -dx, -dy, np.ones_like(R), X / 8, Y / 8], axis=-1)
        if mode == "shape":
            A = np.concatenate((A, feats), axis=-1)
        w = np.sqrt(wt[use]) / sigma[use]
        mat = A[use] * w[:, None]
        vec = im[use] * w
        if mode == "shape":
            reg = np.zeros((3, 9))
            reg[:, 6:] = np.eye(3) / (peak * 0.4)
            mat = np.vstack([mat, reg])
            vec = np.r_[vec, np.zeros(3)]
        q = np.linalg.lstsq(mat, vec, rcond=1e-8)[0]
        if q[0] <= 0:
            return
        step = np.clip(q[1:3] / q[0], -0.4, 0.4)
        model = A @ q
        u = np.abs(im - model) / sigma
        wt = np.minimum(1, 3 / np.maximum(u, 1e-6))
        if (it >= 2 and max(abs(step)) < 0.0007) or it == 5:
            break
        x, y = np.clip([x + step[0], y + step[1]], -1.5, 1.5)
    return (
        model,
        q[0],
        x + step[0],
        y + step[1],
        q[3] + q[4] * X / 8 + q[5] * Y / 8,
        q[6:] / q[0],
    )


def writecsv(name, rows):
    with (HERE / name).open("w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def summarize(v):
    return np.sqrt(np.nanmean(v**2))


def main():
    z = np.load(HERE / "stamps.npz")
    stars = z["star"]
    d = z["data"]
    dq = z["dq"]
    steps = z["steps"]
    err = z["shot"]
    # All admissible group differences: equal-weight interval mean per integration.
    slopes = np.nanmean(steps, axis=2)
    sky = np.nanmedian(slopes[:, :, (R >= 7) & (R <= 9)], axis=2)
    slopes -= sky[:, :, None, None]
    early = (
        steps[:, :, 0]
        - np.nanmedian(steps[:, :, 0, (R >= 7) & (R <= 9)], axis=2)[:, :, None, None]
    )
    results = []
    growth = []
    shapes = np.full((len(d), 2, 3), np.nan)
    valid = (dq & 1) == 0
    clean = valid & ((dq & 2) == 0)
    fitsout = {}
    for n in range(len(d)):
        p = psf_for(z["x"][n], z["y"][n])
        for i in range(2):
            # Use the same weights in each comparison. Ramps with fewer valid
            # intervals carry a variance penalty consistent with integration time.
            num = np.sum(np.isfinite(steps[n, i]), axis=0)
            sig = np.hypot(err[n], 0.05 if FILTER == "F480M" else 2) * np.sqrt(
                6 / np.maximum(num, 1)
            )
            for mode in METHODS[:-1]:
                raw = early[n, i] if mode == "early" else slopes[n, i]
                fit = solve(
                    raw, sig, clean[n] if mode == "masked" else valid[n], p, mode
                )
                if fit is not None:
                    fitsout[(n, i, mode)] = fit
                    if mode == "shape":
                        shapes[n, i] = fit[-1]
        for a, b in [(0, 1), (0, 2)]:
            early_img = np.nanmean(steps[n, :, a], axis=0)
            late_img = np.nanmean(steps[n, :, b], axis=0)
            # Integrated central fraction requires every pixel within 3.2 px,
            # with the same support at both endpoints.
            good = np.isfinite(early_img) & np.isfinite(late_img) & valid[n]
            core = R <= 1.5
            ap = R <= 3.2
            if not good[ap].all():
                continue
            sky_indices = (R >= 7) & domain & good
            ei = early_img - np.median(early_img[sky_indices])
            li = late_img - np.median(late_img[sky_indices])
            growth.append(
                dict(
                    star=stars[n],
                    dither=int(z["dither"][n]) + 1,
                    from_interval=a + 1,
                    to_interval=b + 1,
                    peak=d[n, 9, 9],
                    raw_fraction=z["raw_fraction"][n],
                    peak_change=li[9, 9] / ei[9, 9] - 1,
                    ap_change=li[ap].sum() / ei[ap].sum() - 1,
                    core_fraction_change=(li[core].sum() / li[ap].sum())
                    / (ei[core].sum() / ei[ap].sum())
                    - 1,
                )
            )
    for n in range(len(d)):
        p = psf_for(z["x"][n], z["y"][n])
        for i in range(2):
            other = (stars == stars[n]) & (np.arange(len(d)) != n)
            if np.isfinite(shapes[other, :, 0]).sum() >= 4:
                sh = np.nanmedian(shapes[other], axis=(0, 1))
                num = np.sum(np.isfinite(steps[n, i]), axis=0)
                sig = np.hypot(err[n], 0.05 if FILTER == "F480M" else 2) * np.sqrt(
                    6 / np.maximum(num, 1)
                )
                fit = solve(slopes[n, i], sig, valid[n], p, shape=sh)
                if fit is not None:
                    fitsout[(n, i, "transferred")] = fit
            test = slopes[n, 1 - i].copy()
            test[~valid[n]] = np.nan
            # Require independent test samples at central pixel and most of disk.
            if not np.isfinite(test[9, 9]) or np.isfinite(test[disk]).sum() < 16:
                continue
            row = dict(
                star=stars[n],
                dither=z["dither"][n] + 1,
                train_int=i + 1,
                x=z["x"][n],
                y=z["y"][n],
                peak=d[n, 9, 9],
                raw_fraction=z["raw_fraction"][n],
                sat_pix=int(z["core_clipped"][n]),
                dq_satpix=int(np.sum(~clean[n] & valid[n] & disk)),
                test_disk_pix=int(np.isfinite(test[disk]).sum()),
                noise_core=summarize((test - slopes[n, i])[disk]) / np.sqrt(2),
            )
            for mode in METHODS:
                fit = fitsout.get((n, i, mode))
                residual = (
                    test - fit[0] if fit is not None else np.full(test.shape, np.nan)
                )
                row.update(
                    {
                        mode + "_flux": fit[1] if fit is not None else np.nan,
                        mode + "_core": summarize(residual[disk]),
                        mode + "_ring": summarize(residual[ring]),
                        mode + "_peak": residual[9, 9],
                    }
                )
            results.append(row)
    writecsv("integration_validation.csv", results)
    writecsv("ramp_evolution.csv", growth)
    marked = stars == 0
    arrs = {
        k: np.stack(
            [
                fitsout[(n, 0, k)][0]
                if (n, 0, k) in fitsout
                else np.full(R.shape, np.nan)
                for n in np.flatnonzero(marked)
            ]
        )
        for k in METHODS
    }
    np.savez_compressed(
        HERE / "marked_integrations.npz",
        observed=slopes[marked, 1],
        early_test=early[marked, 1],
        dq=dq[marked],
        dither=z["dither"][marked] + 1,
        **arrs,
    )
    print("validation records", len(results), flush=True)


if __name__ == "__main__":
    main()
