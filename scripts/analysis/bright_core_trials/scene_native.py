"""Direct CAL photometry on NRCB2 and NRCBLONG, drizzled to the released m7 grid."""

import argparse
import csv
import re
import warnings
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS, FITSFixedWarning
from dither_population import CoreGrid, candidates
from drizzle.resample import Drizzle
from scene_data import sky_plane
from scene_model import CORE, RAD, RING, SKY
from scipy.special import eval_hermitenorm

warnings.simplefilter("ignore", FITSFixedWarning)
NATIVE_Y, NATIVE_X = np.mgrid[-14:15, -14:15]
NATIVE_R = np.hypot(NATIVE_X, NATIVE_Y)
STARCUTS = {"F212N": 10500, "F480M": 390}
KEYS = [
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
]


def aligned_wcs(h, tab):
    hdr = h.copy()
    for k in KEYS:
        hdr[k] = tab[k]
    return WCS(hdr).celestial


def shape_basis(cx, cy):
    x = NATIVE_X - cx
    y = NATIVE_Y - cy
    a = np.exp(-0.5 * (x * x + y * y))
    taper = np.clip(4.5 - np.hypot(x, y), 0, 1)
    degrees = [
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
    b = np.stack(
        [
            eval_hermitenorm(i, x) * eval_hermitenorm(j, y) * a * taper
            for i, j in degrees
        ],
        -1,
    )
    b -= a[:, :, None] * b.sum(axis=(0, 1)) / a.sum()
    return b / np.max(abs(b), axis=(0, 1))


def fit_native(data, sigma, valid, spline, cut, floor):
    keep = valid & (NATIVE_R <= 8) & (NATIVE_R >= cut)
    ann = valid & (NATIVE_R >= 6) & (NATIVE_R <= 9)
    if keep.sum() < 60 or ann.sum() < 25:
        return None
    sigma = np.hypot(sigma, max(floor, 0.7 * np.median(sigma[ann])))
    x = y = 0.0
    weights = np.ones_like(data)
    sol = None
    for _ in range(6):
        xx = NATIVE_X - x
        yy = NATIVE_Y - y
        p = spline.ev(yy, xx)
        gx = spline.ev(yy, xx, dy=1)
        gy = spline.ev(yy, xx, dx=1)
        design = np.stack(
            [p, -gx, -gy, np.ones_like(xx), NATIVE_X / 8, NATIVE_Y / 8], -1
        )
        w = np.sqrt(weights[keep]) / sigma[keep]
        sol = np.linalg.lstsq(design[keep] * w[:, None], data[keep] * w, rcond=None)[0]
        if sol[0] <= 0:
            return None
        dx, dy = np.clip(sol[1:3] / sol[0], -0.4, 0.4)
        x, y = np.clip([x + dx, y + dy], -1.5, 1.5)
        d = (data - design @ sol) / sigma
        weights = np.minimum(1, 3 / np.maximum(abs(d), 1e-6))
        if max(abs(dx), abs(dy)) < 0.001:
            break
    star = render(spline, x, y, sol[0])
    bg = sol[3] + sol[4] * NATIVE_X / 8 + sol[5] * NATIVE_Y / 8
    peak = sol[0] * spline.ev(0, 0)
    b = shape_basis(x, y)
    use = keep & (NATIVE_R < 4.5)
    w = (
        np.minimum(1, 10 / np.maximum(abs((data - bg - star) / sigma), 1e-5))[use]
        ** 0.5
    )
    a = b[use] * peak * (w / sigma[use])[:, None]
    coeff = np.linalg.solve(
        a.T @ a + np.eye(b.shape[-1]) / 0.008**2,
        a.T @ ((data - bg - star)[use] * w / sigma[use]),
    )
    return {
        "x": x,
        "y": y,
        "flux": sol[0],
        "star": star,
        "peak": peak,
        "basis": b,
        "coeff": coeff,
    }


def render(spline, x, y, flux):
    m = flux * spline.ev(NATIVE_Y - y, NATIVE_X - x)
    return np.where(np.hypot(NATIVE_X - x, NATIVE_Y - y) < 11.5, m, 0.0)


def context_masks(ctx, idx):
    return (
        ctx[idx // 32].astype("uint32") & (np.uint32(1) << np.uint32(idx % 32))
    ) != 0


def features(e):
    return [
        e["x"] / 600,
        e["y"] / 600,
        np.log(max(e["peak"], 1)) / 0.65,
        0.35 * np.sin(2 * np.pi * e["cx"]),
        0.35 * np.cos(2 * np.pi * e["cx"]),
        0.35 * np.sin(2 * np.pi * e["cy"]),
        0.35 * np.cos(2 * np.pi * e["cy"]),
    ]


def drizzle(a, weights, pixmap, pixfrac):
    d = Drizzle(out_shape=(21, 21), disable_ctx=True, fillval="nan")
    d.add_image(
        np.nan_to_num(a).astype("f4"),
        exptime=1.0,
        pixmap=pixmap,
        weight_map=weights.astype("f4"),
        pixfrac=pixfrac,
    )
    return d.out_img, d.out_wht


def rms(a, mask):
    return np.sqrt(np.mean(a[mask] ** 2))


def run(obs, filt, args):
    det = args.sw_detector if filt == "F212N" else "nrcblong"
    stem = f"jw10678-o{obs}_t001_nircam_clear-{filt.lower()}-merged"
    files = sorted(
        {
            p.name: p
            for root in args.cal
            for p in root.glob(f"jw10678{obs}001_02101_*_{det}_cal.fits")
        }.values()
    )
    if len(files) != 6:
        raise ValueError("Six full CAL products are required for each detector.")
    core = det if filt == "F212N" else "nrcb5"
    grid = CoreGrid(args.grid / f"epsf_core_{core}_{filt.lower()}.fits")
    bystar = {}
    fitstars = []
    companion = {}
    if args.blend_dir:
        with (args.blend_dir / f"{obs}_{filt}_blends.csv").open() as fp:
            for row in csv.DictReader(fp):
                companion[int(row["source"]), int(row["exposure"]) - 1] = tuple(
                    float(row[k]) for k in ("dx", "dy", "neighbor_flux")
                )

    def match(suffix):
        return next(
            p / (stem + suffix)
            for p in args.data_dir
            if (p / (stem + suffix)).is_file()
        )

    with ExitStack() as stack:

        def op(p):
            return stack.enter_context(fits.open(p, memmap=False, lazy_load_hdus=True))

        # Mosaic FITS are large. Retain their memory-mapped science and context arrays.
        m = stack.enter_context(fits.open(match("_i2d.fits"), memmap=True))
        r = stack.enter_context(
            fits.open(
                match("_resbgsub_hybpsf_m7_daophot_basic_mergedcat_residual_i2d.fits"),
                memmap=True,
            )
        )
        ms = m["SCI"].data
        mr = r["SCI"].data
        mw = WCS(m["SCI"].header).celestial
        ctx = m["CON"].data
        if not np.allclose(mw.wcs.crval, WCS(r["SCI"].header).celestial.wcs.crval):
            raise ValueError("mosaic WCS")
        # The celestial labels were rolled after the original images were drizzled.
        # Their preserved WCS recovers the detector-to-output-pixel mapping.
        if m["SCI"].header.get("ROLLCORR") and "ROLLWBAK" in m:
            mw = WCS(m["ROLLWBAK"].header).celestial
        hdr = m["HDRTAB"].data
        names = [
            re.sub(r"_(destreak|cal|crf|align)\.fits$", "", s) for s in hdr["FILENAME"]
        ]
        if m[0].header["RESWHT"] != "exptime":
            raise ValueError("Expected exposure-time weights")
        pixfrac = m[0].header["PIXFRAC"]
        ids = []
        ws = []
        exps = []
        for di, path in enumerate(files):
            hd = op(path)
            sci = hd["SCI"].data
            er = hd["ERR"].data
            dq = hd["DQ"].data
            # A finite CAL slope may carry SATURATED because late groups saturated.
            # The actual CON includes these rates; enforce DO_NOT_USE on resampling.
            # Keep the conservative target discovery mask as a separate choice.
            ok = np.isfinite(sci) & np.isfinite(er) & (er > 0) & ((dq & 1) == 0)
            if args.exclude_saturated:
                ok &= (dq & 2) == 0
            idx = names.index(path.name.removesuffix("_cal.fits"))
            ids.append(idx)
            w = aligned_wcs(hd["SCI"].header, hdr[idx])
            ws.append(w)
            # JWST exptime drizzle weights use integration measurement time.
            exps.append(hdr[idx]["TMEASURE"])
            if di == 0:
                src = candidates(
                    sci,
                    er,
                    ok if args.include_saturated_candidates else ok & ((dq & 2) == 0),
                    filt,
                )
                target_id = None
                if args.target:
                    tx, ty = w.world_to_pixel_values(
                        *mw.pixel_to_world_values(*args.target)
                    )
                    if min(tx, ty, 2047 - tx, 2047 - ty) >= 17:
                        index = int(np.argmin(np.hypot(src[:, 0] - tx, src[:, 1] - ty)))
                        if np.hypot(src[index, 0] - tx, src[index, 1] - ty) > 2:
                            src = np.vstack(
                                [src, [tx, ty, sci[round(float(ty)), round(float(tx))]]]
                            )
                            index = len(src) - 1
                        src[index, :2] = [tx, ty]
                        target_id = index
                ra, dec = w.pixel_to_world_values(src[:, 0], src[:, 1])
                allx, ally = mw.world_to_pixel_values(ra, dec)
                calibrator = np.random.default_rng(4285).random(len(src)) < 0.6
                mcent = []
                if target_id is not None:
                    calibrator[target_id] = False
                for u, v in zip(allx, ally):
                    a, b = np.rint([u, v]).astype(int)
                    box = ms[b - 2 : b + 3, a - 2 : a + 3]
                    if box.shape != (5, 5) or not np.any(np.isfinite(box)):
                        mcent.append((a, b))
                        continue
                    yy, xx = np.unravel_index(np.nanargmax(box), box.shape)
                    mcent.append((a + xx - 2, b + yy - 2))
                if target_id is not None:
                    mcent[target_id] = tuple(args.target)
            px, py = w.world_to_pixel_values(ra, dec)
            for j, (u, v) in enumerate(zip(px, py)):
                x, y = np.rint([u, v]).astype(int)
                if min(x, y, 2047 - x, 2047 - y) < 17:
                    continue
                near = sci[y - 2 : y + 3, x - 2 : x + 3]
                if not np.isfinite(near).any():
                    continue
                iy, ix = np.unravel_index(np.nanargmax(near), near.shape)
                if j != target_id:
                    x += ix - 2
                    y += iy - 2
                if np.hypot(x - u, y - v) > 2.7:
                    continue
                xx = x + NATIVE_X
                yy = y + NATIVE_Y
                data = sci[yy, xx].astype(float)
                var = np.sqrt(
                    hd["VAR_RNOISE"].data[yy, xx] + hd["VAR_POISSON"].data[yy, xx]
                )
                valid = ok[yy, xx] & np.isfinite(var) & (var > 0)
                spline = grid.spline(x, y)
                floor = 2 if filt == "F212N" else 0.05
                a = fit_native(data, var, valid, spline, 0, floor)
                wk = fit_native(data, var, valid, spline, 2.6, floor)
                if a is None or wk is None:
                    continue
                center = mw.world_to_pixel_values(
                    *w.pixel_to_world_values(x + a["x"], y + a["y"])
                )
                e = {
                    "star": j,
                    "di": di,
                    "x": x,
                    "y": y,
                    "cx": a["x"],
                    "cy": a["y"],
                    "peak": a["peak"],
                    "opt": a,
                    "wing": wk["star"],
                    "skyx": float(center[0]),
                    "skyy": float(center[1]),
                    "sci": data,
                    "good": valid,
                    "spline": spline,
                    "sigma": var,
                    "satflag": int(np.any((dq[yy, xx][NATIVE_R <= 2] & 2) != 0)),
                }
                fitstars.append(e)
                bystar.setdefault(j, []).append(e)
            # Release full-frame arrays between exposures.
            hd.close()
        bank = np.array([features(t) for t in fitstars])
        coefs = np.array([t["opt"]["coeff"] for t in fitstars])
        sourceid = np.array([t["star"] for t in fitstars])
        usecal = calibrator[sourceid]
        selected = sorted(bystar)
        rows = []
        images = []
        mlabels = (
            "SCI",
            "PROJECTED_SCI",
            "M7",
            "FRAME_FIXED",
            "FRAME_PEERS",
            "FRAME_FLEX",
            "CORE_MASK",
            "DITHER_HOLD",
            "M7_PEER_DELTA",
            "DITHER_FIELD",
            "DITHER_SHAPE",
            "JOINT_PRIMARY",
            "JOINT_SCENE",
            "EXPECTED_COUNT",
            "SUPPLIED_COUNT",
            "CONTEXT_MATCH",
            "SCI_DIFFERENCE",
            "PROTECTED",
            "PROTECTED_HELD",
        )
        for j in selected:
            visits = bystar[j]
            if len(visits) < 2:
                continue
            mx, my = mcent[j]
            sx = slice(mx - 10, mx + 11)
            sy = slice(my - 10, my + 11)
            scene = ms[sy, sx].astype(float)
            res = mr[sy, sx].astype(float)
            if (
                scene.shape != (21, 21)
                or not np.isfinite((scene + res)[RAD <= 10]).all()
            ):
                continue
            c = ctx[:, sy, sx]
            masks = [context_masks(c, k) for k in range(len(hdr))]
            outside = np.any(
                [mask for k, mask in enumerate(masks) if k not in ids], axis=0
            )
            expected = np.sum(masks, axis=0)
            captured = np.zeros_like(expected)
            extra = np.zeros_like(expected)
            numer = np.zeros((11, 21, 21))
            den = np.zeros((21, 21))
            center_diff = []
            ncomp = 0
            ncomptable = 0
            rels = []
            for t in visits:
                di = t["di"]
                a = t["opt"]
                spline = t["spline"]
                w = ws[di]
                others = [s for s in visits if s["di"] != di]
                ux, uy = np.median([[s["skyx"], s["skyy"]] for s in others], axis=0)
                hx, hy = w.world_to_pixel_values(*mw.pixel_to_world_values(ux, uy))
                hflux = np.median([s["opt"]["flux"] for s in others])
                hold = render(spline, hx - t["x"], hy - t["y"], hflux)
                center_diff.append(np.hypot(t["skyx"] - ux, t["skyy"] - uy))

                refs = np.flatnonzero(usecal & (sourceid != j))
                ds = np.sum((bank[refs] - features(t)) ** 2, axis=1)
                near = refs[np.argsort(ds)[:30]]
                peer = a["peak"] * (a["basis"] @ np.median(coefs[near], axis=0))
                flex = a["peak"] * (a["basis"] @ a["coeff"])
                hold_basis = shape_basis(hx - t["x"], hy - t["y"])
                hold_peak = hflux * spline.ev(0, 0)
                held_features = features(
                    {
                        "x": t["x"],
                        "y": t["y"],
                        "cx": hx - t["x"],
                        "cy": hy - t["y"],
                        "peak": hold_peak,
                    }
                )
                held_near = refs[
                    np.argsort(np.sum((bank[refs] - held_features) ** 2, axis=1))[:30]
                ]
                hold_field = hold + hold_peak * (
                    hold_basis @ np.median(coefs[held_near], axis=0)
                )
                hold_own = hold + hold_peak * (
                    hold_basis @ np.median([v["opt"]["coeff"] for v in others], axis=0)
                )
                jprimary = a["star"] + peer
                neighbor = np.zeros_like(jprimary)
                if (j, di) in companion:
                    ncomptable += 1
                    dx, dy, ratio = companion[j, di]
                    rels.append(ratio)
                    if ratio > 0:
                        # This neighbor was inferred by the independent native
                        # dither_blends experiment using only OTHER exposures.
                        wx2, wy2 = ws[0].pixel_to_world_values(
                            src[j, 0] + dx, src[j, 1] + dy
                        )
                        px2, py2 = w.world_to_pixel_values(wx2, wy2)
                        wx0, wy0 = ws[0].pixel_to_world_values(src[j, 0], src[j, 1])
                        px0, py0 = w.world_to_pixel_values(wx0, wy0)
                        neighbor = render(
                            spline,
                            a["x"] + px2 - px0,
                            a["y"] + py2 - py0,
                            ratio * a["flux"],
                        )
                        sub = fit_native(
                            t["sci"] - neighbor,
                            t["sigma"],
                            t["good"],
                            spline,
                            0,
                            2 if filt == "F212N" else 0.05,
                        )
                        if sub is not None:
                            jprimary = sub["star"] + sub["peak"] * (
                                sub["basis"] @ np.median(coefs[near], axis=0)
                            )
                            ncomp += 1
                        else:
                            neighbor[:] = 0.0

                wx, wy = w.pixel_to_world_values(t["x"] + NATIVE_X, t["y"] + NATIVE_Y)
                xx, yy = mw.world_to_pixel_values(wx, wy)
                pixmap = np.stack((xx - mx + 10, yy - my + 10), -1)
                data = t["sci"]
                good = t["good"]
                mask = masks[ids[di]]
                # Accumulate actual per-pixel expected exposure sets and overlap weights.
                for k, img in enumerate(
                    (
                        data,
                        data - a["star"],
                        data - a["star"] - peer,
                        data - a["star"] - flex,
                        data - t["wing"],
                        data - hold,
                        peer,
                        data - hold_field,
                        data - hold_own,
                        data - jprimary,
                        data - jprimary - neighbor,
                    )
                ):
                    out, weight = drizzle(img, good, pixmap, pixfrac)
                    if k == 0:
                        present = (weight > 1e-6) & np.isfinite(out)
                        captured += present & mask
                        extra += present & ~mask
                        ww = np.where(mask & present, weight * exps[di], 0)
                        den += ww
                    numer[k] += np.nan_to_num(out) * ww
            pred = numer / np.where(den > 0, den, np.nan)
            if not np.isfinite(pred[:, RAD <= 10]).all():
                continue
            (
                raw,
                fixed,
                field,
                flex,
                wing,
                hold,
                change,
                hold_field,
                hold_own,
                jprim,
                jscene,
            ) = pred
            equal = (captured == expected) & (expected > 0)
            # Independent of m7: calculate the native-to-mosaic raw SCI closure first.
            difference = scene - raw
            closed = difference - sky_plane(difference)[0]
            m7 = res - sky_plane(res)[0]
            native = [im - sky_plane(im)[0] for im in [fixed, field, flex, wing, hold]]
            transfer = m7 - change
            p = scene[10, 10] - np.median(scene[SKY])
            whole = RAD <= 10
            corr = np.corrcoef(scene[CORE | RING], raw[CORE | RING])[0, 1]
            row = {
                "obs": obs,
                "filter": filt,
                "source": j,
                "training_anchor": int(calibrator[j]),
                "x": mx,
                "y": my,
                "science_peak": p,
                "bright": int(p > STARCUTS[filt]),
                "ncal": len(visits),
                "targeted": int(target_id == j),
                "satflag_exposures": sum(q["satflag"] for q in visits),
                "context_complete": int(equal[whole].all()),
                "n_comp_table": ncomptable,
                "n_comp_accepted": ncomp,
                "companion_ratio": np.median(rels) if rels else np.nan,
                "core_context": float(np.mean(equal[CORE])),
                "all_context": float(np.mean(equal[whole])),
                "extra_context": float(np.mean(extra[whole] > 0)),
                "other_detector": float(np.mean(outside[whole])),
                "raw_correlation": corr,
                "raw_noadjust_core": rms(difference, CORE),
                "raw_noadjust_frac": rms(difference, CORE) / p,
                "weight_median_ratio": np.median(
                    den[CORE] / m["WHT"].data[sy, sx][CORE]
                ),
                "raw_closure_core": rms(closed, CORE),
                "raw_closure_frac": rms(closed, CORE) / p,
                "raw_closure_ring": rms(closed, RING),
                "raw_sky_offset": float(np.median(difference[SKY])),
                "dither_astrometry_median": float(np.median(center_diff)),
            }
            for method, im in zip(
                (
                    "m7",
                    "fixed",
                    "field",
                    "flex",
                    "wings",
                    "held_dither",
                    "m7_delta",
                    "held_field",
                    "held_shape",
                    "joint_primary",
                    "joint_scene",
                ),
                [
                    m7,
                    *native,
                    transfer,
                    *[
                        im - sky_plane(im)[0]
                        for im in (hold_field, hold_own, jprim, jscene)
                    ],
                ],
            ):
                row[method + "_core"] = rms(im, CORE)
                row[method + "_ring"] = rms(im, RING)
                row[method + "_gain"] = 1 - rms(im, CORE) / rms(m7, CORE)
            protected_stamps = [
                np.full_like(scene, np.nan),
                np.full_like(scene, np.nan),
            ]
            if args.inject:
                from scene_native_inject import throughput

                keys = [
                    f"{name}_throughput_{sep}px"
                    for sep in (2, 5)
                    for name in (
                        "fixed",
                        "field",
                        "flex",
                        "held_shape",
                        "protected",
                        "m7_delta",
                        "protected_held",
                    )
                ]
                row.update(
                    dict.fromkeys(
                        [
                            *keys,
                            "protected_core",
                            "protected_ring",
                            "protected_gain",
                            "protected_held_core",
                            "protected_held_ring",
                            "protected_held_gain",
                        ],
                        np.nan,
                    )
                )
                if row["context_complete"] and row["bright"]:
                    values, protected_stamps = throughput(
                        visits,
                        ws,
                        mw,
                        mx,
                        my,
                        exps,
                        ids,
                        masks,
                        bank,
                        coefs,
                        refs,
                        0.03,
                        filt,
                        [10678, int(obs), int(mx), int(my)],
                        pixfrac,
                    )
                    row.update(values)
            if args.inject:
                row["protected_held_gain"] = (
                    1 - row["protected_held_core"] / row["m7_core"]
                )
                row["protected_gain"] = 1 - row["protected_core"] / row["m7_core"]
            rows.append(row)
            images.append(
                np.stack(
                    (
                        scene,
                        raw,
                        res,
                        fixed,
                        field,
                        flex,
                        wing,
                        hold,
                        res - change,
                        hold_field,
                        hold_own,
                        jprim,
                        jscene,
                        expected,
                        captured,
                        equal,
                        difference,
                        *protected_stamps,
                    )
                ).astype("f4")
            )
        print(
            obs,
            filt,
            "detected",
            len(src),
            "scored",
            len(rows),
            "complete",
            sum(r["context_complete"] for r in rows),
            flush=True,
        )
        stem2 = f"{obs}_{filt}"
        with (args.out / (stem2 + ".csv")).open("w", newline="") as fp:
            wr = csv.DictWriter(fp, fieldnames=rows[0])
            wr.writeheader()
            wr.writerows(rows)
        np.savez_compressed(
            args.out / (stem2 + ".npz"),
            images=images,
            planes=mlabels,
            xy=[[r["x"], r["y"]] for r in rows],
        )

        eligible = np.array(
            [row["context_complete"] and row["bright"] for row in rows], bool
        )
        if eligible.any():
            selected_rows = [
                rr for rr, keep in zip(rows, eligible, strict=True) if keep
            ]
            primary = fits.PrimaryHDU()
            primary.header["PROGRAM"] = 10678
            primary.header["OBSNUM"] = obs
            primary.header["FILTER"] = filt
            primary.header["DETECTOR"] = det
            primary.header["SATMASK"] = args.exclude_saturated
            primary.header["SATDISC"] = args.include_saturated_candidates
            primary.header["PIXORIG"] = 0
            hdus = [
                primary,
                fits.BinTableHDU(Table(rows=selected_rows), name="TARGETS"),
            ]
            for name, data in zip(
                mlabels, np.asarray(images)[eligible].transpose(1, 0, 2, 3), strict=True
            ):
                h = fits.ImageHDU(data, name=name)
                h.header["BUNIT"] = (
                    "count"
                    if name in ("EXPECTED_COUNT", "SUPPLIED_COUNT", "CONTEXT_MATCH")
                    else "MJy/sr"
                )
                hdus.append(h)
            fits.HDUList(hdus).writeto(
                args.out / (stem2 + "_bright.fits"), overwrite=True, checksum=True
            )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--exclude-saturated",
        action="store_true",
        help="Exclude DQ.SATURATED in addition to DO_NOT_USE, reproducing the conservative comparison",
    )
    ap.add_argument(
        "--include-saturated-candidates",
        action="store_true",
        help="Supplemental discovery including finite detector count rates with late saturation flags",
    )
    ap.add_argument("--cal", type=Path, nargs="+", required=True)
    ap.add_argument("--sw-detector", default="nrcb2", choices=["nrcb2", "nrcb4"])
    ap.add_argument(
        "--target",
        nargs=2,
        type=int,
        help="Explicit additional zero-based mosaic pixel coordinate",
    )
    ap.add_argument("--data-dir", nargs="+", type=Path, required=True)
    ap.add_argument("--grid", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--blend-dir", type=Path, help="Optional output directory of dither_blends.py"
    )
    ap.add_argument(
        "--inject",
        action="store_true",
        help="Project 3%-flux synthetic companions through all contributing CAL fits",
    )
    ap.add_argument("--obs", nargs="+", default=["068", "118"])
    ap.add_argument("--filter", nargs="+", default=["F212N", "F480M"])
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for o in args.obs:
        for f in args.filter:
            run(o, f, args)
