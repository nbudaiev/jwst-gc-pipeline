"""Finite-difference 1% companion throughput through the native fits and drizzle."""

from config import MOSAIC

import csv
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from drizzle.resample import Drizzle
from measure import HERE, X, Y, psf_for
from shape_modes import fit_flex
from project import XOUT, YOUT, skyplane, filt, aligned_wcs


def main():
    z = np.load(HERE / "stamps.npz")
    c = np.load(HERE / "official_cal_corrections.npz")
    ps = np.genfromtxt(HERE / "official_m7_projection.csv", names=True, delimiter=",")
    complete = ps[
        (ps["complete"] == 1) & (ps["peak"] > (500 if filt == "F480M" else 7000))
    ]
    # Fixed deterministic sample covers every SW bright star and up to 72 LW stars.
    rng = np.random.default_rng(10678)
    if len(complete) > 72:
        complete = complete[np.sort(rng.choice(len(complete), 72, replace=False))]
    ms = MOSAIC
    with fits.open(ms) as hd:
        mw = WCS(hd["ROLLWBAK" if "ROLLWBAK" in hd else "SCI"].header).celestial
        wcs = aligned_wcs(
            sorted((HERE / "cache").glob("*_cal.fits")), hd["HDRTAB"].data
        )
    st = z["star"]
    di = z["dither"]
    dd = z["data"]
    errs = z["shot"]
    dq = z["dq"]
    x = z["x"]
    y = z["y"]
    offset = np.zeros((len(wcs), 2))

    ix = {a: k for k, a in enumerate(c["index"])}
    co = c["coeff"]
    rows = []
    for a in complete:
        star = int(a["star"])
        xx = int(a["x"])
        yy = int(a["y"])
        angle = star * 2.399963
        ns = [j for j in np.where(st == star)[0] if j in ix]
        for sep in (2, 3, 5):
            dx = sep * np.cos(angle)
            dy = sep * np.sin(angle)
            ideal, fix, field = [
                Drizzle(out_shape=(21, 21), disable_ctx=True, fillval="nan")
                for _ in range(3)
            ]
            for j in ns:
                d = di[j]
                w = wcs[d]
                k = ix[j]
                sx, sy = offset[d]
                good = ((dq[j] & 1) == 0) & np.isfinite(dd[j])
                psf = psf_for(x[j], y[j])
                sig = np.hypot(errs[j], 0.05 if filt == "F480M" else 2)
                orig = fit_flex(dd[j], sig, good, psf)
                if orig is None:
                    continue
                model, peak, cx, cy, _, basis, bg = orig
                ox, oy = mw.world_to_pixel_values(
                    *w.pixel_to_world_values(x[j] + cx - sx, y[j] + cy - sy)
                )
                ax, ay = w.world_to_pixel_values(
                    *mw.pixel_to_world_values(ox + dx, oy + dy)
                )
                inc = (
                    0.01
                    * peak
                    / psf.ev(0, 0)
                    * psf.ev(Y - (ay + sy - y[j]), X - (ax + sx - x[j]))
                )
                altered = fit_flex(dd[j] + inc, sig, good, psf)
                if altered is None:
                    continue
                m2, pk2, cx2, cy2, _, b2, bg2 = altered
                recovered = inc - ((m2 - bg2) - (model - bg))
                recovered_field = recovered - (
                    pk2 * (b2 @ co[k]) - peak * (basis @ co[k])
                )
                tx, ty = mw.world_to_pixel_values(
                    *w.pixel_to_world_values(x[j] + X - sx, y[j] + Y - sy)
                )
                pm = np.stack((tx - xx + 10, ty - yy + 10), axis=-1)
                for obj, img in zip(
                    [ideal, fix, field], [inc, recovered, recovered_field]
                ):
                    obj.add_image(
                        np.nan_to_num(img).astype("f4"),
                        exptime=1.0,
                        pixmap=pm,
                        weight_map=good.astype("f4"),
                        pixfrac=1.0,
                    )
            template = ideal.out_img
            if template is None or not np.isfinite(template).any():
                continue
            iy, ixx = np.unravel_index(np.nanargmax(template), template.shape)
            support = np.hypot(XOUT - (ixx - 10), YOUT - (iy - 10)) <= 2.5
            norm = np.nansum(template[support] ** 2)
            row = dict(star=star, x=xx, y=yy, peak=a["peak"], sep=sep)
            for name, obj in [("fixed", fix), ("field", field)]:
                im = obj.out_img - skyplane(obj.out_img)
                row[name] = np.nansum(im[support] * template[support]) / norm
            rows.append(row)
    with (HERE / "drizzled_companions.csv").open("w", newline="") as fp:
        wr = csv.DictWriter(fp, fieldnames=rows[0])
        wr.writeheader()
        wr.writerows(rows)
    print("drizzled injections", len(rows))


if __name__ == "__main__":
    main()
