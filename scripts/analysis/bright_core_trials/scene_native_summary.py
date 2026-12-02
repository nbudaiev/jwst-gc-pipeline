"""Summarize matched, context-complete detector-to-mosaic comparisons."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scene_data import sky_plane
from scene_gallery import norm
from scene_model import CORE, RING


def main(folder):
    summaries = []
    panels = []
    for obs in ("068", "118"):
        for filt in ("F212N", "F480M"):
            key = obs + "_" + filt
            source = np.atleast_1d(
                np.genfromtxt(
                    folder / (key + ".csv"),
                    names=True,
                    delimiter=",",
                    dtype=None,
                    encoding=None,
                )
            )
            with np.load(folder / (key + ".npz")) as arrays:
                imgs = arrays["images"]
                names = list(arrays["planes"])
                geom = source["context_complete"] == 1
                bright = source["bright"] == 1
                for cohort, take in [
                    ("all_complete", geom),
                    ("bright_complete", geom & bright),
                    (
                        "bright_test_stars",
                        geom & bright & (source["training_anchor"] == 0),
                    ),
                ]:
                    s = source[take]
                    row = {"obs": obs, "filter": filt, "cohort": cohort, "n": len(s)}
                    for k in (
                        "raw_closure_frac",
                        "raw_noadjust_frac",
                        "raw_closure_core",
                        "weight_median_ratio",
                        "dither_astrometry_median",
                        "m7_core",
                        "m7_ring",
                        "field_core",
                        "field_ring",
                        "held_shape_core",
                        "held_shape_ring",
                    ):
                        row[k + "_median"] = np.median(s[k])
                    row["raw_closure_frac_90"] = np.quantile(s["raw_closure_frac"], 0.9)
                    for m in [
                        "fixed",
                        "field",
                        "flex",
                        "wings",
                        "held_dither",
                        "held_field",
                        "held_shape",
                        "m7_delta",
                    ]:
                        gains = s[m + "_gain"]
                        row[m + "_gain"] = np.median(gains)
                        row[m + "_improved"] = np.sum(gains > 0)
                        row[m + "_ring_gain"] = np.median(
                            1 - s[m + "_ring"] / s["m7_ring"]
                        )
                    summaries.append(row)
                # The visual examples come closest to each field's median result.
                ids = np.flatnonzero(geom & bright)
                ix = ids[
                    np.argmin(
                        abs(
                            source["field_gain"][ids]
                            - np.median(source["field_gain"][ids])
                        )
                    )
                ]
                st = source[ix]
                imgs[ix, names.index("M7")]
                sc = imgs[ix, names.index("SCI")]
                residuals = [
                    imgs[ix, names.index(k)].astype("f8")
                    for k in ("M7", "FRAME_PEERS", "DITHER_SHAPE")
                ]
                residuals = [z - sky_plane(z)[0] for z in residuals]
                panels.append((obs, filt, st, sc, residuals))
    with (folder / "native_summary.csv").open("w", newline="") as h:
        w = csv.DictWriter(h, fieldnames=summaries[0])
        w.writeheader()
        w.writerows(summaries)
    fig, ax = plt.subplots(4, 4, figsize=(10, 10.5), layout="constrained")
    for i, (obs, filt, s, science, resids) in enumerate(panels):
        rn = norm(resids[0])
        sn = norm(science, True)
        for j, (a, img) in enumerate(zip(ax[i], [science, *resids], strict=True)):
            a.imshow(
                img,
                origin="lower",
                cmap="gray" if j == 0 else "RdBu_r",
                interpolation="nearest",
                norm=sn if j == 0 else rn,
            )
            a.set_xticks([])
            a.set_yticks([])
            if i == 0:
                a.set_title(
                    [
                        "Science",
                        "Released m7",
                        "Native + peer shape",
                        "Other-dither fit",
                    ][j],
                    fontweight="bold",
                )
            if j == 0:
                a.set_ylabel(f"{filt} · o{obs}\n({s['x']}, {s['y']})")
                a.set_xlabel(f"Peak {s['science_peak']:.0f} MJy/sr")
            else:
                a.set_xlabel(
                    f"Core {np.sqrt(np.mean(img[CORE] ** 2)):.1f}   Ring {np.sqrt(np.mean(img[RING] ** 2)):.1f}"
                )
        cb = fig.colorbar(ax[i, -1].images[0], ax=ax[i, -1], fraction=0.046, pad=0.04)
        cb.set_ticks(
            [-rn.vmax, 0, rn.vmax], labels=[f"−{rn.vmax:.0f}", "0", f"+{rn.vmax:.0f}"]
        )
        cb.set_label("MJy/sr")
    fig.savefig(folder / "native_median_stars.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    main(p.parse_args().results)
