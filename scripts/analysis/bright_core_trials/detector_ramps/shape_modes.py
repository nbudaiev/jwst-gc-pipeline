"""Cross-validated compact, smooth deviations from the empirical PSF.

Each test integration is untouched by the fit. A separate variant transfers
coefficients only between distinct sky objects, and another from other dithers
of the same object. Injection response identifies real companion flux absorbed
by model freedoms. All basis amplitudes use the same fixed prior in each filter.
"""

from config import FILTER

import sys
import numpy as np
from scipy.special import eval_hermitenorm
from measure import HERE, X, Y, R, disk, ring, solve, psf_for, writecsv, summarize
from collections import defaultdict

MODES = ("fixed", "flex", "field", "dithers")
degree = [
    (2, 0),
    (1, 1),
    (0, 2),
    (3, 0),
    (2, 1),
    (1, 2),
    (0, 3),
    (4, 0),
    (2, 2),
    (0, 4),
]


def basis(cx, cy):
    x = X - cx
    y = Y - cy
    base = np.exp(-0.5 * (x * x + y * y))
    taper = np.clip(4.5 - np.hypot(x, y), 0, 1)
    b = np.stack(
        [
            eval_hermitenorm(i, x) * eval_hermitenorm(j, y) * base * taper
            for i, j in degree
        ],
        axis=-1,
    )
    b -= base[:, :, None] * b.sum(axis=(0, 1)) / base.sum()
    return b / np.max(np.abs(b), axis=(0, 1))


def features(x, y, peak, cx, cy):
    return np.column_stack(
        [
            x / 600,
            y / 600,
            np.log(np.maximum(peak, 1)) / 0.65,
            0.35 * np.sin(2 * np.pi * cx),
            0.35 * np.cos(2 * np.pi * cx),
            0.35 * np.sin(2 * np.pi * cy),
            0.35 * np.cos(2 * np.pi * cy),
        ]
    )


def fit_flex(data, sigma, valid, psf, prior=0.008):
    f = solve(data, sigma, valid, psf)
    if f is None:
        return
    model, flux, cx, cy, bg, _ = f
    # Normalization in detector counts makes the Gaussian prior on deviations
    # an explicit fractional departure from the reference star's peak.
    peak = flux * float(psf.ev(0, 0))
    b = basis(cx, cy)
    good = (
        valid
        & (R <= 4.5)
        & np.isfinite(data)
        & np.isfinite(model)
        & np.isfinite(sigma)
        & (sigma > 0)
    )
    u = (data - model)[good] / sigma[good]
    weights = np.sqrt(np.minimum(1, 10 / np.maximum(np.abs(u), 1.0e-5)))
    a = b[good] * peak * weights[:, None] / sigma[good, None]
    coef = np.linalg.solve(
        a.T @ a + np.eye(len(degree)) / prior**2, a.T @ (u * weights)
    )
    return model, peak, cx, cy, coef, b, bg


def main():
    z = np.load(HERE / "stamps.npz")
    st = z["star"]
    di = z["dither"]
    x = z["x"]
    y = z["y"]
    d = z["data"]
    dq = z["dq"]
    raw = z["raw_fraction"]
    errs = z["shot"]
    steps = z["steps"]
    slopes = np.nanmean(steps, axis=2)
    sky = np.nanmedian(slopes[:, :, (R >= 7) & (R <= 9)], axis=2)
    slopes -= sky[:, :, None, None]
    sigmas = np.hypot(errs[:, None], 2 if FILTER != "F480M" else 0.05) * np.sqrt(
        6 / np.maximum(np.sum(np.isfinite(steps), axis=2), 1)
    )
    valid = (dq & 1) == 0
    official = "official" in sys.argv
    if official:
        official_raw = np.load(HERE / "official_integrations.npz")["science"]
        slopes = official_raw.copy()
        slopes -= np.nanmedian(slopes[:, :, (R >= 7) & (R <= 9)], axis=2)[
            :, :, None, None
        ]
        sigmas = np.broadcast_to(
            np.hypot(errs[:, None], 2 if FILTER != "F480M" else 0.05) * np.sqrt(2),
            slopes.shape,
        )
    n = len(st)
    coefficients = np.full((n, 2, len(degree)), np.nan)
    xy = np.full((n, 2, 2), np.nan)
    rows = []
    tr = []
    data = {}
    for j in range(n):
        psf = psf_for(x[j], y[j])
        for i in range(2):
            fit = fit_flex(slopes[j, i], sigmas[j, i], valid[j], psf)
            if fit is None:
                continue
            model, peak, cx, cy, c, b, bg = fit
            coefficients[j, i] = c
            xy[j, i] = cx, cy
            data[(j, i)] = fit
    cmed = np.nanmedian(coefficients, axis=1)
    xymean = np.nanmean(xy, axis=1)
    pp = d[:, 9, 9]
    desc = features(x, y, pp, xymean[:, 0], xymean[:, 1])
    np.savez_compressed(
        HERE / ("official_training.npz" if official else "raw_training.npz"),
        x=x,
        y=y,
        peak=pp,
        cx=xymean[:, 0],
        cy=xymean[:, 1],
        coef=cmed,
        star=st,
    )
    chosen = {}
    shown = defaultdict(list)
    calrows = []
    calout = defaultdict(list)
    for j in range(n):
        if not np.isfinite(desc[j]).all():
            continue
        pool = (st != st[j]) & np.isfinite(desc).all(axis=1) & np.isfinite(cmed[:, 0])
        if pool.sum() < 12:
            continue

        def calibrate(a, b, peakval):
            f = features(
                np.array([x[j]]),
                np.array([y[j]]),
                np.array([peakval]),
                np.array([a]),
                np.array([b]),
            )[0]
            dist = np.sum((desc[pool] - f) ** 2, axis=1)
            near = np.argsort(dist)[:30]
            return np.median(cmed[pool][near], axis=0)

        psf = psf_for(x[j], y[j])
        calfit = fit_flex(
            d[j], np.hypot(errs[j], 0.05 if FILTER == "F480M" else 2), valid[j], psf
        )
        if calfit is not None:
            model, peak, cx, cy, c, b, bg = calfit
            co = calibrate(cx, cy, pp[j])
            base = d[j] - model
            base[~valid[j]] = np.nan
            change = peak * (b @ co)
            calrows.append(
                dict(
                    star=st[j],
                    dither=di[j] + 1,
                    peak=pp[j],
                    raw_fraction=raw[j],
                    fixed_core=summarize(base[disk]),
                    field_core=summarize((base - change)[disk]),
                    fixed_ring=summarize(base[ring]),
                    field_ring=summarize((base - change)[ring]),
                )
            )
            hold_fixed = []
            hold_field = []
            for ii in range(2):
                if (j, ii) not in data:
                    continue
                hm, hp, hx, hy, hcoef, hb, hbg = data[j, ii]
                ht = (
                    (official_raw[j, 1 - ii] if official else slopes[j, 1 - ii])
                    - hm
                    + hbg
                )
                hold_fixed.append(ht)
                hold_field.append(ht - hp * (hb @ calibrate(hx, hy, pp[j])))
            hold_fixed = (
                np.nanmean(hold_fixed, axis=0)
                if hold_fixed
                else np.full(R.shape, np.nan)
            )
            hold_field = (
                np.nanmean(hold_field, axis=0)
                if hold_field
                else np.full(R.shape, np.nan)
            )
            for k, v in dict(
                hold_fixed=hold_fixed,
                hold_field=hold_field,
                index=j,
                star=st[j],
                dither=di[j],
                cx=cx,
                cy=cy,
                delta=change,
                fixed_residual=base + bg,
                peak=peak,
                coeff=co,
            ).items():
                calout[k].append(v)
        other = (st == st[j]) & (di != di[j]) & np.isfinite(cmed[:, 0])
        own = (
            np.nanmedian(cmed[other], axis=0)
            if other.sum() > 1
            else np.full(len(degree), np.nan)
        )
        for i in range(2):
            if (j, i) not in data:
                continue
            first = slopes[j, i]
            test = slopes[j, 1 - i].copy()
            test[~valid[j]] = np.nan
            if not np.isfinite(test[9, 9]) or np.isfinite(test[disk]).sum() < 16:
                continue
            model, peak, cx, cy, c, b, bg = data[j, i]
            co = calibrate(cx, cy, pp[j])
            row = dict(
                star=st[j],
                dither=di[j] + 1,
                train_int=i + 1,
                peak=pp[j],
                raw_fraction=raw[j],
                sat_pix=z["core_clipped"][j],
            )
            row["noise_core"] = summarize((test - first)[disk]) / np.sqrt(2.0)
            for mode, q in zip(MODES, [np.zeros_like(co), c, co, own]):
                res = test - (model + peak * (b @ q))
                row[mode + "_core"] = summarize(res[disk])
                row[mode + "_ring"] = summarize(res[ring])
                if st[j] == 0 and i == 0:
                    shown[mode].append(res)
            if st[j] == 0 and i == 0:
                shown["test"].append(test)
                shown["dither"].append(di[j] + 1)
            rows.append(row)
            # Fixed balanced subset (one integration and one dither per sky ID).
            # Compare finite-difference throughput after RE-fitting each injection.
            if i or st[j] in chosen or j % 3:
                continue
            chosen[st[j]] = True
            psf = psf_for(x[j], y[j])
            for sep in (2.0, 3.0, 5.0):
                theta = (st[j] * 2.4) % (2 * np.pi)
                dx = cx + sep * np.cos(theta)
                dy = cy + sep * np.sin(theta)
                inj = psf.ev(Y - dy, X - dx)
                inj *= 0.01 * peak / np.max(inj)
                alt = fit_flex(first + inj, sigmas[j, i], valid[j], psf)
                if alt is None:
                    continue
                m2, pk2, xx, yy, c2, b2, bg2 = alt
                # Matched-filter response at known injected position; an identical
                # baseline injection and original residual cancel blends and noise.
                window = (
                    valid[j] & np.isfinite(test) & (np.hypot(X - dx, Y - dy) <= 2.0)
                )
                trrow = dict(star=st[j], dither=di[j] + 1, sep=sep, peak=pp[j])
                co2 = calibrate(xx, yy, pp[j] + inj[9, 9])
                for mode, q, q2 in zip(
                    MODES,
                    [np.zeros_like(co), c, co, own],
                    [np.zeros_like(co), c2, co2, own],
                ):
                    lost = m2 + pk2 * (b2 @ q2) - model - peak * (b @ q)
                    trrow[mode] = np.sum((inj - lost)[window] * inj[window]) / np.sum(
                        inj[window] ** 2
                    )
                tr.append(trrow)
    prefix = "official_" if official else ""
    np.savez_compressed(
        HERE / (prefix + "cal_corrections.npz"),
        **{k: np.array(v) for k, v in calout.items()},
    )
    writecsv(prefix + "cal_validation.csv", calrows)
    writecsv(prefix + "shape_validation.csv", rows)
    writecsv(prefix + "companion_response.csv", tr)
    np.savez_compressed(
        HERE / (prefix + "shape_marked.npz"),
        **{k: np.array(v) for k, v in shown.items()},
    )
    print("scored", len(rows), "injection records", len(tr), flush=True)


if __name__ == "__main__":
    main()
