"""Measure paired final m7 residuals at independently selected science peaks."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path

import astropy.units as u
import matplotlib
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from compare_field_catalogs import positions, score
from scipy.ndimage import maximum_filter

Y, X = np.mgrid[-9:10, -9:10]
R = np.hypot(X, Y)
CORE = R <= 3
RING = (R > 3) & (R <= 6)
ANN = (R > 6) & (R <= 9)


def single(directory, pattern):
    paths = list(directory.glob(pattern))
    if len(paths) != 1:
        raise ValueError(
            f"Expected one match for {pattern} in {directory}, got {paths}"
        )
    return paths[0]


def verified_wcs(hdus):
    wcs = WCS(hdus[0]["SCI"].header).celestial
    ny, nx = hdus[0]["SCI"].shape
    x, y = np.meshgrid([0, nx / 2, nx - 1], [0, ny / 2, ny - 1])
    sky = wcs.pixel_to_world(x, y)
    for h in hdus[1:]:
        if h["SCI"].shape != (ny, nx):
            raise ValueError("Different mosaic shapes")
        u_, v_ = WCS(h["SCI"].header).celestial.world_to_pixel(sky)
        if np.hypot(x - u_, y - v_).max() > 0.02:
            raise ValueError("Different pixel grids")
    return wcs


def measure(baseline, fixed, band):
    threshold = {"F212N": 10500.0, "F480M": 390.0}[band]
    dirs = [baseline, fixed]
    cats = [
        Table.read(
            single(p / "catalogs", f"{band.lower()}*merged*m7*dao_basic_vetted.fits")
        )
        for p in dirs
    ]
    rows, stamps = [], []
    with ExitStack() as stack:

        def load(p):
            return stack.enter_context(fits.open(p))

        bd, fd = [p / band / "pipeline" for p in dirs]
        science = load(single(bd, "*-merged_data_i2d.fits"))
        fixed_science = load(single(fd, "*-merged_data_i2d.fits"))
        arms = [
            load(single(d, "*-merged*m7_daophot_basic_mergedcat_residual_i2d.fits"))
            for d in (bd, fd)
        ]
        w = verified_wcs([science, fixed_science, *arms])
        img = science["SCI"].data
        ny, nx = img.shape
        for y0 in range(9, ny - 9, 256):
            y1 = min(ny - 9, y0 + 256)
            slab = np.nan_to_num(img[y0 - 2 : y1 + 2], nan=-np.inf)
            peak = maximum_filter(slab, size=5)
            yy, xx = np.nonzero((slab[2:-2] == peak[2:-2]) & (slab[2:-2] > threshold))
            for y, x in zip(yy + y0, xx):
                if not 9 <= x < nx - 9:
                    continue
                sl = np.s_[y - 9 : y + 10, x - 9 : x + 10]
                signal = img[sl]
                if not np.isfinite(signal).all():
                    continue
                peak_sb = signal[9, 9] - np.median(signal[ANN])
                if peak_sb < threshold:
                    continue
                exposures = sum(
                    (int(layer[y, x]) & 0xFFFFFFFF).bit_count()
                    for layer in science["CON"].data
                )
                if exposures < 2:
                    continue
                if not np.allclose(
                    signal, fixed_science["SCI"].data[sl], rtol=1e-5, atol=0.02
                ):
                    raise ValueError(f"Different science data at {x},{y}")
                patches = [h["SCI"].data[sl].astype(float) for h in arms]
                if not all(np.isfinite(p).all() for p in patches):
                    continue
                patches = [p - np.median(p[ANN]) for p in patches]
                rms = [
                    [float(np.sqrt(np.mean(p[m] ** 2))) for m in (CORE, RING)]
                    for p in patches
                ]
                sg = w.pixel_to_world(x, y)
                rows.append(
                    (x, y, sg.ra.deg, sg.dec.deg, peak_sb, exposures, *rms[0], *rms[1])
                )
                stamps.append(np.array([signal - np.median(signal[ANN]), *patches]))
    table = Table(
        rows=rows,
        names=(
            "x",
            "y",
            "ra",
            "dec",
            "peak",
            "coverage",
            "core_before",
            "ring_before",
            "core_after",
            "ring_after",
        ),
        dtype=(int, int, float, float, float, int, float, float, float, float),
    )
    for region in ("core", "ring"):
        table[region + "_gain"] = (
            1 - table[region + "_after"] / table[region + "_before"]
        )
    for arm, cat in zip(("baseline", "fixed"), cats):
        if len(rows) and len(cat):
            i, d, _ = positions(table).match_to_catalog_sky(positions(cat))
            table[arm + "_matched"] = d.to_value(u.mas) < (
                45 if band == "F212N" else 90
            )
            table[arm + "_sat"] = (
                np.asarray(cat["is_saturated"], bool)[i] & table[arm + "_matched"]
            )
        else:
            table[arm + "_matched"] = np.zeros(len(table), bool)
            table[arm + "_sat"] = np.zeros(len(table), bool)
    return table, stamps, score(*cats, (30 if band == "F212N" else 60) * u.mas)


def write_measurements(baseline, fixed, band, out, label):
    t, stamps, stats = measure(baseline, fixed, band)
    stats = {"catalog": stats}
    for name, mask in [
        ("all", np.ones(len(t), bool)),
        ("unsaturated_in_baseline", t["baseline_matched"] & ~t["baseline_sat"]),
    ]:
        group = t[mask]
        stats[name] = {
            "eligible": len(group),
            "improved": int(np.sum(group["core_gain"] > 0)),
            "core_gain_median": float(np.median(group["core_gain"]))
            if len(group)
            else None,
            "ring_gain_median": float(np.median(group["ring_gain"]))
            if len(group)
            else None,
            "worse_over_20pct": int(np.sum(group["core_gain"] < -0.2)),
        }
    out.mkdir(parents=True, exist_ok=True)
    t.write(out / f"{label}.ecsv", overwrite=True)
    (out / f"{label}.json").write_text(json.dumps(stats, indent=2) + "\n")
    if not len(t):
        return stats
    order = np.argsort(t["core_gain"])
    picked = order[
        np.unique(
            np.rint(np.linspace(0, len(order) - 1, min(5, len(order)))).astype(int)
        )
    ]
    fig, axes = plt.subplots(
        len(picked),
        3,
        squeeze=False,
        figsize=(7.8, 2.25 * len(picked)),
        constrained_layout=True,
    )
    for ax, title in zip(axes[0], ("Science", "Baseline m7", "Fixed m7")):
        ax.set_title(title)
    for row, i in zip(axes, picked):
        s, b, a = stamps[i]
        lim = max(1, np.percentile(abs(np.stack((b, a))), 99))
        row[0].imshow(
            np.arcsinh(s / max(1, t["peak"][i] / 40)), origin="lower", cmap="gray"
        )
        for ax, p, metric in zip(row[1:], (b, a), ("core_before", "core_after")):
            plot = ax.imshow(p, origin="lower", vmin=-lim, vmax=lim, cmap="RdBu_r")
            ax.set_xlabel(f"Core RMS {t[metric][i]:.1f}")
        fig.colorbar(plot, ax=row[1:].tolist(), shrink=0.65, label="MJy/sr")
        row[0].set_xlabel(
            f"({t['x'][i]}, {t['y'][i]})   {100 * t['core_gain'][i]:+.1f}%"
        )
        for ax in row:
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle(
        f"{label.replace('_', ' ')}   ·   stars ordered by paired core RMS change"
    )
    fig.savefig(out / f"{label}.png", dpi=150)
    plt.close(fig)
    return stats


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("baseline", "fixed", "out"):
        p.add_argument(arg, type=Path)
    p.add_argument("band", choices=["F212N", "F480M"])
    p.add_argument("label")
    a = p.parse_args()
    print(
        json.dumps(
            write_measurements(a.baseline, a.fixed, a.band, a.out, a.label), indent=2
        )
    )
