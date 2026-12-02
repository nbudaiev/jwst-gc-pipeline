"""Compare a survey-frame extraction with its control and the archived m7 mosaic at the same sky positions."""

import argparse
import json
import warnings
from contextlib import ExitStack
from pathlib import Path

import matplotlib
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import FITSFixedWarning

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from field_residuals import ANN, CORE, RING, measure, single, verified_wcs


def stamp(img, x, y):
    return img[y - 9 : y + 10, x - 9 : x + 10].astype(float)


def describe(values):
    clean = np.array(values, dtype=float)
    clean = clean[np.isfinite(clean)]
    return (
        None
        if not len(clean)
        else {
            "median": float(np.median(clean)),
            "p16": float(np.percentile(clean, 16)),
            "p84": float(np.percentile(clean, 84)),
        }
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("obs", choices=["068", "118", "135"])
    p.add_argument("band", choices=["F212N", "F480M"])
    p.add_argument("baseline", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--archive-dir",
        required=True,
        type=Path,
        help="Directory with the archived science and m7 residual mosaics",
    )
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    warnings.simplefilter("ignore", FITSFixedWarning)
    t, stamps, catalog = measure(a.baseline, a.candidate, a.band)
    (a.out / "catalog.json").write_text(json.dumps(catalog, indent=2) + "\n")
    if not len(t):
        (a.out / "summary.json").write_text('{"eligible":0}\n')
        return
    down = a.archive_dir
    hdrstem = f"jw10678-o{a.obs}_*{a.band.lower()}-merged"
    release_science = single(down, hdrstem + "_i2d.fits")
    release_resid = single(
        down, hdrstem + "*m7_daophot_basic_mergedcat_residual_i2d.fits"
    )
    with ExitStack() as context:

        def load(path):
            return context.enter_context(fits.open(path))

        arch_sc, arch_re = [load(p) for p in (release_science, release_resid)]
        aw = verified_wcs([arch_sc, arch_re])
        cur = load(single(a.baseline / a.band / "pipeline", "*-merged_data_i2d.fits"))
        xy = aw.world_to_pixel(SkyCoord(t["ra"], t["dec"], unit="deg"))
        arcs = []
        results = []
        ny, nx = arch_sc["SCI"].shape
        for i, row in enumerate(t):
            ax, ay = round(float(xy[0][i])), round(float(xy[1][i]))
            x, y = row["x"], row["y"]
            err = stamp(cur["ERR"].data, x, y)
            _, b, c = stamps[i]
            valid = CORE & np.isfinite(err) & (err > 0)

            normalized = [
                float(np.sqrt(np.mean((arr[valid] / err[valid]) ** 2)))
                if valid.any()
                else np.nan
                for arr in (b, c)
            ]
            vals = [ax, ay, np.nan, np.nan, np.nan, np.nan, *normalized]
            ar = np.full((19, 19), np.nan)
            if 9 <= ax < nx - 9 and 9 <= ay < ny - 9:
                ar = stamp(arch_re["SCI"].data, ax, ay)
                signal = stamp(arch_sc["SCI"].data, ax, ay)
                if np.isfinite(ar).all() and np.isfinite(signal).all():
                    ar -= np.median(ar[ANN])
                    vals[2:6] = [np.sqrt(np.mean(ar[m] ** 2)) for m in (CORE, RING)] + [
                        signal[9, 9] - np.median(signal[ANN]),
                        np.max(np.abs(ar[CORE])),
                    ]
            arcs.append(ar)
            results.append(vals)
    names = [
        "release_x",
        "release_y",
        "release_core",
        "release_ring",
        "release_peak",
        "release_max_core",
        "baseline_core_rms_in_err",
        "candidate_core_rms_in_err",
    ]
    for name, v in zip(names, np.asarray(results).T):
        t[name] = v
    for key, flux in [
        ("release_core", "release_peak"),
        ("core_before", "peak"),
        ("core_after", "peak"),
    ]:
        t[key + "_percent_peak"] = 100 * t[key] / t[flux]
    t["fixed_to_release_gain"] = 1 - t["core_after"] / t["release_core"]
    t.write(a.out / "all_stars.fits", overwrite=True)
    stats = {
        "eligible": len(t),
        "local_baseline": str(a.baseline.resolve()),
        "local_candidate": str(a.candidate.resolve()),
        "archive_residual": str(release_resid),
        "archive_pixel_center": "nearest unresampled pixel to local science peak",
        "science_selection_peak_MJy_sr": 10500 if a.band == "F212N" else 390,
        "cohorts": {},
    }
    for label, mask in [
        ("all", np.ones(len(t), bool)),
        ("baseline_saturated", t["baseline_sat"]),
        ("baseline_unsaturated", t["baseline_matched"] & ~t["baseline_sat"]),
        ("without_baseline_catalog_match", ~t["baseline_matched"]),
    ]:
        s = t[mask]
        g = s["core_gain"]
        stats["cohorts"][label] = dict(
            n=len(s),
            improved_1pct=int(sum(g > 0.01)),
            worse_1pct=int(sum(g < -0.01)),
            worse_20pct=int(sum(g < -0.20)),
            **{
                name: describe(s[name])
                for name in [
                    "release_core",
                    "core_before",
                    "core_after",
                    "core_gain",
                    "ring_gain",
                    "fixed_to_release_gain",
                    "release_core_percent_peak",
                    "core_before_percent_peak",
                    "core_after_percent_peak",
                    "baseline_core_rms_in_err",
                    "candidate_core_rms_in_err",
                ]
            },
        )
    (a.out / "summary.json").write_text(json.dumps(stats, indent=2) + "\n")
    ids = np.argsort(t["core_gain"])
    selected = list(
        dict.fromkeys(
            ids[round(i * (len(ids) - 1))] for i in [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1]
        )
    )
    if a.obs == "135" and a.band == "F212N":
        d = np.hypot(t["release_x"] - 7577, t["release_y"] - 1660)
        if min(d) < 3 and np.argmin(d) not in selected:
            selected.insert(0, int(np.argmin(d)))
    fig, axes = plt.subplots(
        len(selected), 4, figsize=(10, len(selected) * 2.05 + 0.6), squeeze=False
    )
    for ax, k in zip(axes, selected):
        signal, b, c = stamps[k]
        ar = arcs[k]
        row = t[k]
        # The three residual images of each star have one signed MJy/sr range.
        vs = max(1.0, np.nanpercentile(np.abs([b, c, ar]), 98))
        ax[0].imshow(
            np.arcsinh(signal / max(1.0, row["peak"] * 0.01)),
            origin="lower",
            cmap="gray",
        )
        ax[0].set_ylabel(
            f"({int(row['release_x'])}, {int(row['release_y'])})\npeak {row['peak']:,.0f}"
        )
        for j, (arr, key) in enumerate(
            [(ar, "release_core"), (b, "core_before"), (c, "core_after")], 1
        ):
            ax[j].imshow(
                arr,
                origin="lower",
                vmin=-vs,
                vmax=vs,
                cmap="RdBu_r",
                interpolation="nearest",
            )
            ax[j].set_xlabel(
                f"core {row[key]:.1f}"
                + (f"   {row['core_gain']:+.0%}" if j == 3 else "")
            )
        ax[0].set_xlabel(f"residual scale ±{vs:.0f}")
        for panel in ax:
            panel.set_xticks([])
            panel.set_yticks([])
    for panel, lbl in zip(
        axes[0], ["Science", "Archived m7", "Rerun control", "Rerun candidate"]
    ):
        panel.set_title(lbl)
    fig.suptitle(f"o{a.obs} {a.band} · core RMS in MJy/sr", y=0.997)
    fig.tight_layout()
    fig.savefig(a.out / "residuals.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
