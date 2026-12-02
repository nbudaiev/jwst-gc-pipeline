"""Drizzle the native calibration onto the released mosaic; compare to actual m7.

The SCI check measures registration and input coverage as an independent control.
Exposures from the other module/detector are not synthesized. The complete
context subset is the primary test of correction transfer into production.
"""

from config import FILTER, MOSAIC, M7

import sys
import csv
import warnings
from collections import defaultdict
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS, FITSFixedWarning
from drizzle.resample import Drizzle
from measure import HERE, X, Y

warnings.simplefilter("ignore", FITSFixedWarning)
filt = "F480M" if FILTER == "F480M" else "F212N"
YOUT, XOUT = np.mgrid[-10:11, -10:11]
RR = np.hypot(XOUT, YOUT)
core = RR <= 3
ring = (RR > 3) & (RR <= 7)
sky = (RR >= 8) & (RR <= 10)


def skyplane(im):
    A = np.stack((np.ones_like(RR), XOUT / 10, YOUT / 10), -1)
    good = sky & np.isfinite(im)
    for _ in range(3):
        bb = np.linalg.lstsq(A[good], im[good], rcond=None)[0]
        diff = im - A @ bb
        mid = np.median(diff[good])
        noise = max(1.4826 * np.median(abs(diff[good] - mid)), 1e-5)
        good = sky & (abs(diff - mid) < 3.5 * noise)
    return A @ bb


def aligned_wcs(files, hdrtab):
    result = []
    for f in files:
        # The release HDRTAB preserves the linear WCS adopted for each input.
        # The CAL header supplies the corresponding detector SIP polynomial.
        row = next(
            t for t in hdrtab if f.name.removesuffix("_cal.fits") in t["FILENAME"]
        )
        h = fits.getheader(f, 1)
        for key in (
            "CRPIX1",
            "CRPIX2",
            "CRVAL1",
            "CRVAL2",
            "CD1_1",
            "CD1_2",
            "CD2_1",
            "CD2_2",
            "CTYPE1",
            "CTYPE2",
        ):
            h[key] = row[key]
        result.append(WCS(h).celestial)
    return result


def rms(a):
    return np.sqrt(np.nanmean(a * a))


def main():
    prefix = "official_" if "official" in sys.argv else ""

    cache = HERE / "cache"
    z = np.load(HERE / "stamps.npz")
    alpha = np.load(HERE / (prefix + "cal_corrections.npz"))
    fs = sorted(cache.glob("*_cal.fits"))
    xyshift = np.zeros((len(fs), 2))
    mi = MOSAIC
    ri = M7
    rateints = (
        np.load(HERE / "official_integrations.npz")["science"]
        if "official" in sys.argv
        else None
    )
    cat = []
    st = z["star"]
    ix = z["x"]
    iy = z["y"]
    di = z["dither"]
    dd = z["data"]
    dq = z["dq"]
    raw = z["raw_fraction"]
    lookup = {a: k for k, a in enumerate(alpha["index"])}
    native = alpha["delta"]
    fixed_res = alpha["fixed_residual"]
    hold0 = alpha["hold_fixed"]
    hold1 = alpha["hold_field"]
    images = defaultdict(list)
    with fits.open(mi) as sci, fits.open(ri) as resid:
        ms = sci["SCI"].data
        mr = resid["SCI"].data
        mw = WCS(sci["ROLLWBAK" if "ROLLWBAK" in sci else "SCI"].header).celestial
        wcs = aligned_wcs(fs, sci["HDRTAB"].data)
        names = sci["HDRTAB"].data["FILENAME"]
        ctx = sci["CON"].data
        for star in np.unique(st):
            sel = np.where(st == star)[0]
            kept = [a for a in sel if a in lookup]
            if len(kept) < 2:
                continue
            # Centre on actual mosaic brightness peak within 2 pixels of the catalog location.
            xx = int(round(z["mosaic_x"][star]))
            yy = int(round(z["mosaic_y"][star]))
            if min(xx, yy, ms.shape[1] - xx, ms.shape[0] - yy) < 13:
                continue
            near = ms[yy - 2 : yy + 3, xx - 2 : xx + 3]
            if not np.isfinite(near).any():
                continue
            py, px = np.unravel_index(np.nanargmax(near), near.shape)
            xx += px - 2
            yy += py - 2
            entire = [
                names[i * 32 + j]
                for i, bits in enumerate(ctx[:, yy, xx])
                for j in range(32)
                if (int(bits) >> j) & 1
            ]
            expected = {
                name.split("_")[2] + "_" + name.split("_")[3] for name in entire
            }
            present = {
                fs[di[n]].name.split("_")[2] + "_" + fs[di[n]].name.split("_")[3]
                for n in kept
            }
            science = ms[yy + YOUT, xx + XOUT].astype(float)
            res = mr[yy + YOUT, xx + XOUT].astype(float)
            if not np.isfinite(res[core | sky]).all():
                continue
            m7 = res - skyplane(res)
            agg = [
                Drizzle(out_shape=(21, 21), disable_ctx=True, fillval="nan")
                for _ in range(6)
            ]
            for n in kept:
                d = di[n]
                w = wcs[d]
                ax, ay = xyshift[d]
                k = lookup[n]
                wx, wy = w.pixel_to_world_values(ix[n] + X - ax, iy[n] + Y - ay)
                tx, ty = mw.world_to_pixel_values(wx, wy)
                pixmap = np.stack((tx - xx + 10, ty - yy + 10), axis=-1)
                good = ((dq[n] & 1) == 0) & np.isfinite(dd[n])
                split_noise = (
                    (rateints[n, 1] - rateints[n, 0]) / 2
                    if rateints is not None
                    else np.zeros_like(dd[n])
                )
                for obj, arr in zip(
                    agg,
                    [dd[n], native[k], fixed_res[k], split_noise, hold0[k], hold1[k]],
                ):
                    obj.add_image(
                        np.nan_to_num(arr).astype("f4"),
                        exptime=1.0,
                        pixmap=pixmap,
                        weight_map=(good & np.isfinite(arr)).astype("f4"),
                        pixfrac=1.0,
                    )
            pred, change, natbase, noise, hold_fixed, hold_field = (
                a.out_img for a in agg
            )
            hold_fixed = hold_fixed - skyplane(hold_fixed)
            hold_field = hold_field - skyplane(hold_field)
            raw_base = natbase.copy()
            natbase = natbase - skyplane(natbase)
            noise = noise - skyplane(noise)
            cov = len(present & expected) / max(len(expected), 1)
            # For partial coverage the native weighted mean correction is diluted
            # by the fraction of contributing context files available.
            change = np.nan_to_num(change) * cov
            corr = np.corrcoef(science[core | ring], pred[core | ring])[0, 1]
            delta = m7 - change
            native_res = natbase - change
            closure = science - pred
            closure -= skyplane(closure)
            same_fixed = science - pred + raw_base
            same_fixed -= skyplane(same_fixed)
            same_sci = science - pred + raw_base - change
            same_sci -= skyplane(same_sci)
            for k, v in dict(
                science=science,
                m7=m7,
                change=change,
                projected=pred,
                closure=closure,
                same_fixed=same_fixed,
                same_sci=same_sci,
                noise=noise,
                hold_fixed=hold_fixed,
                hold_field=hold_field,
                native_fixed=natbase,
                native_field=native_res,
            ).items():
                images[k].append(v)
            cat.append(
                dict(
                    star=star,
                    x=xx,
                    y=yy,
                    peak=np.nanmax(science[core]) - np.nanmedian(science[sky]),
                    n_native=len(kept),
                    n_context=len(expected),
                    context_fraction=cov,
                    complete=int(expected == present),
                    science_corr=corr,
                    science_rel_rms=rms((science - pred)[core])
                    / np.nanmax(science[core]),
                    raw_fraction=np.nanmedian(raw[kept]),
                    hold_fixed_core=rms(hold_fixed[core]),
                    hold_field_core=rms(hold_field[core]),
                    hold_fixed_ring=rms(hold_fixed[ring]),
                    hold_field_ring=rms(hold_field[ring]),
                    same_fixed_core=rms(same_fixed[core]),
                    same_fixed_ring=rms(same_fixed[ring]),
                    same_sci_core=rms(same_sci[core]),
                    same_sci_ring=rms(same_sci[ring]),
                    closure_core=rms(closure[core]),
                    noise_core=rms(noise[core]),
                    noise_ring=rms(noise[ring]),
                    m7_core=rms(m7[core]),
                    transfer_core=rms(delta[core]),
                    m7_ring=rms(m7[ring]),
                    transfer_ring=rms(delta[ring]),
                    native_fixed_core=rms(natbase[core]),
                    native_field_core=rms(native_res[core]),
                    native_fixed_ring=rms(natbase[ring]),
                    native_field_ring=rms(native_res[ring]),
                )
            )
    out = HERE / (prefix + "m7_projection.csv")
    with out.open("w", newline="") as fp:
        wr = csv.DictWriter(fp, fieldnames=cat[0])
        wr.writeheader()
        wr.writerows(cat)
    np.savez_compressed(
        HERE / (prefix + "m7_projection.npz"),
        **{k: np.array(v, dtype="f4") for k, v in images.items()},
        star=[a["star"] for a in cat],
    )
    print(len(cat), "mosaic stars", sum(a["complete"] for a in cat), "complete context")


if __name__ == "__main__":
    main()
