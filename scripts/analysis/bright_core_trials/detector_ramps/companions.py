"""Test persistent secondary peaks using independent dither halves and integrations."""

import csv
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy import ndimage
from drizzle.resample import Drizzle
from config import MOSAIC
from measure import HERE, X, Y, R, domain, psf_for
from shape_modes import basis, fit_flex
from project import filt, aligned_wcs, XOUT, YOUT, RR, core, ring, skyplane, rms


def two_source(im, sigma, good, psf, co, start, companion):
    # Primary field coefficient is fixed from other stars. Both positive fluxes
    # and local positions are fitted on TRAIN image only.
    cx, cy = start
    nx, ny = companion
    clean = good & np.isfinite(im) & np.isfinite(sigma) & (sigma > 0) & domain
    if clean.sum() < 70:
        return None
    wt = np.ones(R.shape)
    ppeak = float(psf.ev(0, 0))
    for it in range(8):
        x1, y1 = X - cx, Y - cy
        x2, y2 = X - nx, Y - ny
        p1 = psf.ev(y1, x1) + ppeak * (basis(cx, cy) @ co)
        p2 = psf.ev(y2, x2)
        a = np.stack(
            [
                p1,
                -psf.ev(y1, x1, dy=1),
                -psf.ev(y1, x1, dx=1),
                p2,
                -psf.ev(y2, x2, dy=1),
                -psf.ev(y2, x2, dx=1),
                np.ones_like(R),
                X / 8,
                Y / 8,
            ],
            axis=-1,
        )
        w = np.sqrt(wt[clean]) / sigma[clean]
        q = np.linalg.lstsq(a[clean] * w[:, None], im[clean] * w, rcond=1e-8)[0]
        if q[0] <= 0 or q[3] <= 0 or q[3] > 0.8 * q[0]:
            return None
        pstep = np.clip(q[1:3] / q[0], -0.25, 0.25)
        nstep = np.clip(q[4:6] / q[3], -0.25, 0.25)
        model = a @ q
        wt = np.minimum(1, 3.0 / np.maximum(abs(im - model) / sigma, 1.0e-5))
        if it >= 2 and max(np.max(abs(pstep)), np.max(abs(nstep))) < 0.002:
            break
        if it < 7:
            cx, cy = np.clip(
                [cx + pstep[0], cy + pstep[1]],
                np.array(start) - 0.7,
                np.array(start) + 0.7,
            )
            nx, ny = np.clip(
                [nx + nstep[0], ny + nstep[1]],
                np.array(companion) - 0.65,
                np.array(companion) + 0.65,
            )
    stars = model - q[6] - q[7] * X / 8 - q[8] * Y / 8
    return stars, q[3] / q[0]


def candidate(im, sig, peak):
    # Independent positive source detection in separate dither halves.
    v = ndimage.gaussian_filter(np.nan_to_num(im - skyplane(im)), 0.65)
    ok = (RR >= 1.8) & (RR <= 6.8)
    iy, ix = np.unravel_index(np.argmax(np.where(ok, v, -np.inf)), v.shape)
    if v[iy, ix] < max(6 * sig, 0.012 * peak):
        return
    sy, sx = slice(iy - 1, iy + 2), slice(ix - 1, ix + 2)
    wt = np.maximum(v[sy, sx] - 0.35 * v[iy, ix], 0.0)
    return np.array(
        [np.sum(XOUT[sy, sx] * wt) / wt.sum(), np.sum(YOUT[sy, sx] * wt) / wt.sum()]
    )


def main():
    z = np.load(HERE / "stamps.npz")
    ct = np.load(HERE / "official_cal_corrections.npz")
    cat = np.genfromtxt(HERE / "official_m7_projection.csv", delimiter=",", names=True)
    f = cat[(cat["complete"] > 0) & (cat["peak"] > (500 if filt == "F480M" else 7000))]
    science = MOSAIC
    fs = sorted((HERE / "cache").glob("*_cal.fits"))
    with fits.open(science) as h:
        mw = WCS(h["ROLLWBAK" if "ROLLWBAK" in h else "SCI"].header).celestial
        ws = aligned_wcs(fs, h["HDRTAB"].data)
    ids = z["star"]
    di = z["dither"]
    xx = z["x"]
    yy = z["y"]
    im = z["data"]
    dq = z["dq"]
    err = z["shot"]
    rates = np.load(HERE / "official_integrations.npz")["science"]
    mx = ct["cx"]
    my = ct["cy"]
    co = ct["coeff"]
    nat = ct["fixed_residual"] - ct["delta"]
    ix = {v: k for k, v in enumerate(ct["index"])}
    bundle = np.load(HERE / "official_m7_projection.npz")
    raw = {j: v for j, v in zip(bundle["star"], bundle["science"])}
    control = {j: v for j, v in zip(bundle["star"], bundle["same_sci"])}
    rows = []
    planes = []

    def container():
        return Drizzle(out_shape=(21, 21), disable_ctx=True, fillval="nan")

    def add(obj, arr, pos, valid):
        obj.add_image(
            np.nan_to_num(arr).astype("f4"),
            exptime=1.0,
            pixmap=pos,
            weight_map=(valid & np.isfinite(arr)).astype("f4"),
            pixfrac=1.0,
        )

    for a in f:
        sid = int(a["star"])
        x, y = a["x"], a["y"]
        ns = [j for j in np.flatnonzero(ids == sid) if j in ix]
        halves = [container(), container()]
        positions = {}
        valid = {}
        for j in ns:
            w = ws[di[j]]
            ox, oy = mw.world_to_pixel_values(
                *w.pixel_to_world_values(xx[j] + X, yy[j] + Y)
            )
            pm = np.stack((ox - x + 10, oy - y + 10), axis=-1)
            positions[j] = pm
            good = ((dq[j] & 1) == 0) & np.isfinite(im[j])
            valid[j] = good
            add(halves[di[j] % 2], nat[ix[j]], pm, good)
        detection = [
            candidate(h.out_img, a["noise_ring"] * np.sqrt(2), a["peak"])
            if h.out_img is not None
            else None
            for h in halves
        ]
        usable = (
            all(d is not None for d in detection)
            and np.linalg.norm(detection[0] - detection[1]) <= 1.25
        )
        same = control[sid]
        hcore = a["hold_field_core"]
        fring = np.nan
        sep = np.nan
        ratio = np.nan
        if usable:
            model = container()
            hold = container()
            ratios = []
            sep = np.linalg.norm(np.mean(detection, axis=0))
            nsuccess = 0
            for j in ns:
                d = di[j]
                k = ix[j]
                pm = positions[j]
                good = valid[j]
                off = detection[1 - d % 2]
                sx, sy = ws[d].world_to_pixel_values(
                    *mw.pixel_to_world_values(x + off[0], y + off[1])
                )
                npos = (sx - xx[j], sy - yy[j])
                start = (mx[k], my[k])
                psf = psf_for(xx[j], yy[j])
                sig = np.hypot(err[j], 0.05 if filt == "F480M" else 2.0)
                fit = two_source(im[j], sig, good, psf, co[k], start, npos)
                if fit is not None:
                    star_model, frac = fit
                    ratios.append(frac)
                    nsuccess += 1
                else:
                    star_model = im[j] - nat[k]
                add(model, star_model, pm, good)
                cx = []
                for i in (0, 1):
                    train = rates[j, i]
                    one = fit_flex(train, sig * np.sqrt(2), good, psf)
                    if one is None:
                        cx.append(np.full(train.shape, np.nan))
                        continue
                    om, op, ocx, ocy, _, ob, obg = one
                    fi = two_source(
                        train, sig * np.sqrt(2), good, psf, co[k], (ocx, ocy), npos
                    )
                    fallback = om - obg + op * (ob @ co[k])
                    cx.append(rates[j, 1 - i] - (fi[0] if fi is not None else fallback))
                add(hold, np.nanmean(cx, axis=0), pm, good)
            if nsuccess >= 2:
                same = raw[sid] - model.out_img
                same -= skyplane(same)
                h = hold.out_img - skyplane(hold.out_img)
                hcore = rms(h[core])
                fring = rms(h[ring])
                ratio = np.median(ratios)
            else:
                usable = False
        rows.append(
            dict(
                star=sid,
                x=x,
                y=y,
                peak=a["peak"],
                candidate=int(usable),
                separation=sep,
                dx=float(np.mean(detection, axis=0)[0]) if usable else np.nan,
                dy=float(np.mean(detection, axis=0)[1]) if usable else np.nan,
                flux_ratio=ratio,
                m7_core=a["m7_core"],
                one_core=a["same_sci_core"],
                two_core=rms(same[core]),
                one_heldout=a["hold_field_core"],
                two_heldout=hcore,
                m7_ring=a["m7_ring"],
                one_ring=a["same_sci_ring"],
                two_ring=rms(same[ring]),
                heldout_ring=fring,
            )
        )
        planes.append(same)
    with (HERE / "companion_scene.csv").open("w", newline="") as fp:
        wr = csv.DictWriter(fp, fieldnames=rows[0])
        wr.writeheader()
        wr.writerows(rows)
    np.savez_compressed(
        HERE / "companion_scene.npz",
        star=[row["star"] for row in rows],
        residual=planes,
    )


if __name__ == "__main__":
    main()
