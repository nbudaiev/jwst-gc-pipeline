"""Place bright-star scene corrections on the original mosaic grid for inspection."""

import argparse
import csv
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

CENTERS = {
    "068": [(266.55867, -28.94008), (266.55707, -28.97162), (266.5350538, -28.8927778)],
    "118": [(266.69528, -28.53826), (266.68613, -28.50986), (266.6944283, -28.4543557)],
    "135": [(266.87185, -28.32830), (266.83694, -28.30505), (266.8387822, -28.3310414)],
}
NAMES = ("stage14", "stage15", "moduleB")
Y, X = np.mgrid[-10:11, -10:11]
R = np.hypot(X, Y)


def measure(before, after, mask):
    ok = mask & np.isfinite(before + after)
    if not np.any(ok):
        return [0, np.nan, np.nan, np.nan, np.nan]
    sky = np.nanmedian(before[ok])
    a, b = before[ok] - sky, after[ok] - sky
    return [
        ok.sum(),
        np.sqrt(np.mean(a**2)),
        np.sqrt(np.mean(b**2)),
        np.percentile(abs(a), 99),
        np.percentile(abs(b), 99),
    ]


def run(data_dir, scenes, out):
    out.mkdir(exist_ok=True, parents=True)
    scores = []
    for filt in ("F212N", "F480M"):
        with fits.open(scenes / f"{filt}_scenes.fits") as stars:
            cat = stars["TARGETS"].data
            for obs, centers in CENTERS.items():
                stem = f"jw10678-o{obs}_t001_nircam_clear-{filt.lower()}-merged"
                with (
                    fits.open(data_dir / (stem + "_i2d.fits")) as sci,
                    fits.open(
                        data_dir
                        / (
                            stem
                            + "_resbgsub_hybpsf_m7_daophot_basic_mergedcat_residual_i2d.fits"
                        )
                    ) as old,
                ):
                    w = WCS(sci["SCI"].header).celestial
                    for p, (ra, dec) in zip(NAMES, centers):
                        cx, cy = np.rint(w.world_to_pixel_values(ra, dec)).astype(int)
                        half = 640 if filt == "F212N" else 318
                        x0, y0 = max(0, cx - half), max(0, cy - half)
                        ny, nx = old["SCI"].shape
                        x1, y1 = min(nx, cx + half), min(ny, cy + half)
                        sl = np.s_[y0:y1, x0:x1]
                        raw = sci["SCI"].data[sl].copy()
                        base = old["SCI"].data[sl].copy()
                        after = base.copy()
                        held = base.copy()
                        adaptive = base.copy()
                        adaptive_cv = base.copy()
                        coverage = np.zeros(base.shape, np.uint8)
                        distance = np.full(base.shape, np.inf)
                        ids = np.flatnonzero(
                            (cat["obs"] == int(obs))
                            & (cat["x"] >= x0 + 10)
                            & (cat["x"] < x1 - 10)
                            & (cat["y"] >= y0 + 10)
                            & (cat["y"] < y1 - 10)
                        )
                        for i in ids:
                            x, y = cat["x"][i] - x0, cat["y"][i] - y0
                            box = np.s_[y - 10 : y + 11, x - 10 : x + 11]
                            disk = R < (7 if filt == "F212N" else 4.75)
                            good = disk & (R < distance[box])
                            # Assign overlapped pixels to the nearer primary.
                            coverage[box] += disk
                            distance[box][good] = R[good]
                            after[box][good] = stars["PRODUCT"].data[i][good]
                            held[box][good] = stars["WITHHELD"].data[i][good]
                            adaptive[box][good] = stars["ADAPT_ALL"].data[i][good]
                            adaptive_cv[box][good] = stars["ADAPT_CV"].data[i][good]
                        hdr = w.slice(sl).to_header()
                        hdr["BUNIT"] = "MJy/sr"
                        prim = fits.PrimaryHDU()
                        for k, v in [
                            ("PROGRAM", 10678),
                            ("FILTER", filt),
                            ("OBSNUM", obs),
                            ("PATCH", p),
                            ("XORIGIN", x0),
                            ("YORIGIN", y0),
                            ("NSTAR", len(ids)),
                        ]:
                            prim.header[k] = v
                        units = hdr.copy()
                        units.pop("BUNIT")
                        hdus = [prim] + [
                            fits.ImageHDU(a, hdr, name=n)
                            for n, a in [
                                ("SCI", raw),
                                ("M7", base),
                                ("PRODUCT", after),
                                ("WITHHELD", held),
                                ("ADAPT_ALL", adaptive),
                                ("ADAPT_CV", adaptive_cv),
                            ]
                        ]
                        hdus.append(fits.ImageHDU(coverage, units, name="FOOTPRINT"))
                        fits.HDUList(hdus).writeto(
                            out / f"{obs}_{filt}_{p}.fits",
                            overwrite=True,
                            checksum=True,
                        )
                        yy, xx = np.ogrid[y0:y1, x0:x1]
                        scale = 3600 * np.sqrt(abs(np.linalg.det(w.pixel_scale_matrix)))
                        qa = (
                            abs(xx - cx) < (1.5 if p == "stage14" else 2.5) / scale
                        ) & (abs(yy - cy) < (1.5 if p == "stage14" else 2.5) / scale)
                        for label, mask in [
                            ("patch", np.ones(base.shape, bool)),
                            ("qa_window", qa),
                            ("support", coverage > 0),
                            ("bright_cores", distance <= 3),
                        ]:
                            n, b, a, pb, pa = measure(base, after, mask)
                            cv = measure(base, held, mask)
                            adaptive_rms = measure(base, adaptive_cv, mask)[2]
                            scores.append(
                                {
                                    "obs": obs,
                                    "filt": filt,
                                    "patch": p,
                                    "region": label,
                                    "stars": len(ids),
                                    "overlap_pixels": (coverage > 1).sum(),
                                    "finite": n,
                                    "m7_rms": b,
                                    "product_rms": a,
                                    "withheld_rms": cv[2],
                                    "adaptive_cv_rms": adaptive_rms,
                                    "m7_abs_p99": pb,
                                    "product_abs_p99": pa,
                                }
                            )
    with (out / "patch_metrics.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=scores[0])
        w.writeheader()
        w.writerows(scores)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data-dir", "scenes", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    run(a.data_dir, a.scenes, a.out)
