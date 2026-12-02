"""Build linked numerical summaries and equal-scale residual comparisons."""

import argparse
import base64
import csv
import io
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from matplotlib.colors import AsinhNorm
from PIL import Image
from scene_model import CORE, RING


def norm(im, science=False):
    if science:
        lo, hi = np.percentile(im, [5, 99.5])
        return AsinhNorm(linear_width=max((hi - lo) / 30, 1e-4), vmin=lo, vmax=hi)
    scale = max(1e-3, np.percentile(abs(im[CORE | RING]), 98))
    return AsinhNorm(linear_width=scale / 6, vmin=-scale, vmax=scale)


def encode(im, normal, cmap):
    rgb = matplotlib.colormaps[cmap](normal(im), bytes=True)[::-1, :, :3]
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def main(out):
    gallery = []
    summaries = []
    panel = []
    for filt in ("F212N", "F480M"):
        with fits.open(out / (filt + "_scenes.fits"), checksum=True) as h:
            rows = h["TARGETS"].data
            for obs in (0, 68, 118, 135):
                ix = (
                    np.arange(len(rows))
                    if obs == 0
                    else np.where(rows["obs"] == obs)[0]
                )
                summary = {
                    "filter": filt,
                    "obs": obs,
                    "n": len(ix),
                    "improved": int(np.sum(rows["cv_core_gain"][ix] > 0)),
                    "adaptive_improved": int(
                        np.sum(rows["adaptive_core_gain"][ix] > 0)
                    ),
                    "regress_gt10_fixed": int(np.sum(rows["cv_core_gain"][ix] < -0.1)),
                    "regress_gt10_adaptive": int(
                        np.sum(rows["adaptive_core_gain"][ix] < -0.1)
                    ),
                }
                for col in (
                    "cv_core_gain",
                    "cv_ring_gain",
                    "full_core_gain",
                    "adaptive_core_gain",
                    "adaptive_ring_gain",
                    "adaptive_full_core_gain",
                    "adaptive_center_gain",
                    "adaptive_guard_gain",
                    "adaptive_throughput_2px",
                    "adaptive_throughput_3px",
                    "adaptive_throughput_5px",
                    "adaptive_throughput_extended",
                    "center_gain",
                    "guard_gain",
                    "flat_err_core_gain",
                    "blank_gain",
                    "throughput_2px",
                    "throughput_3px",
                    "throughput_5px",
                    "throughput_extended",
                    "m7_core",
                    "cv_core",
                    "full_core",
                    "m7_ring",
                    "cv_ring",
                ):
                    a = rows[col][ix]
                    for label, q in [("p10", 0.1), ("median", 0.5), ("p90", 0.9)]:
                        summary[col + "_" + label] = float(np.nanquantile(a, q))
                summaries.append(summary)
            score = rows["cv_core_gain"]
            med = int(np.argmin(abs(score - np.median(score))))
            low = int(np.argmin(score))
            selected = (
                [int(np.flatnonzero((rows["x"] == 7577) & (rows["y"] == 1660))[0]), low]
                if filt == "F212N"
                else [med, low]
            )
            titles = (
                ["Screenshot star", "Largest fractional regression"]
                if filt == "F212N"
                else ["Median improvement", "Largest fractional regression"]
            )
            for j, row in enumerate(rows):
                science = h["SCI"].data[j]
                sky = h["SKY"].data[j]
                imgs = [
                    h[k].data[j] - sky
                    for k in ("M7", "PRODUCT", "WITHHELD", "ADAPT_ALL", "ADAPT_CV")
                ]
                rn = norm(imgs[0])
                sn = norm(science, True)
                pics = [encode(science, sn, "gray")] + [
                    encode(a, rn, "RdBu_r") for a in imgs
                ]
                values = {
                    k: float(row[k])
                    for k in (
                        "peak",
                        "sky",
                        "noise",
                        "m7_core",
                        "m7_ring",
                        "full_core",
                        "full_ring",
                        "cv_core",
                        "cv_ring",
                        "cv_core_gain",
                        "center_gain",
                        "guard_gain",
                        "throughput_2px",
                        "m7_core_max",
                        "cv_core_max",
                        "adaptive_full_core",
                        "adaptive_full_ring",
                        "adaptive_core",
                        "adaptive_ring",
                        "adaptive_core_gain",
                        "adaptive_center_gain",
                        "adaptive_guard_gain",
                        "adaptive_throughput_2px",
                    )
                }
                gallery.append(
                    dict(
                        **values,
                        id=f"{filt} o{row['obs']:03} {row['x']},{row['y']}",
                        f=filt,
                        o=int(row["obs"]),
                        p=row["patch"],
                        x=int(row["x"]),
                        y=int(row["y"]),
                        lim=rn.vmax,
                        pics=pics,
                    )
                )
                if j in selected:
                    panel.append(
                        (
                            filt,
                            selected.index(j),
                            titles[selected.index(j)],
                            {key: row[key] for key in rows.names},
                            science.copy(),
                            [a.copy() for a in imgs],
                            rn,
                            sn,
                        )
                    )
    with (out / "scene_summary.csv").open("w", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(summaries[0]))
        w.writeheader()
        w.writerows(summaries)
    template = Path(__file__).with_name("scene_viewer.html").read_text()
    (out / "scene_gallery.html").write_text(
        template.replace("/*PAYLOAD*/", json.dumps(gallery, separators=(",", ":")))
    )
    for which in ("all", "screenshot", "screenshot_adaptive"):
        picked = sorted(panel, key=lambda v: (v[0], v[1]))
        if which.startswith("screenshot"):
            picked = picked[:1]
        fig, ax = plt.subplots(
            len(picked),
            4,
            figsize=(10, 2.8 * len(picked)),
            squeeze=False,
            layout="constrained",
        )
        for k, (filt, _, title, row, science, imgs, rn, sn) in enumerate(picked):
            adaptive = which.endswith("_adaptive")
            displays = (
                [science, imgs[0], imgs[3], imgs[4]]
                if adaptive
                else [science, *imgs[:3]]
            )
            for j, (a, img) in enumerate(zip(ax[k], displays, strict=True)):
                a.imshow(
                    img,
                    origin="lower",
                    cmap="gray" if j == 0 else "RdBu_r",
                    norm=sn if j == 0 else rn,
                    interpolation="nearest",
                )
                a.set_xticks([])
                a.set_yticks([])
                if j == 0:
                    a.set_ylabel(f"{filt} · o{row['obs']:03}\n({row['x']}, {row['y']})")
                    a.set_xlabel(title)
                else:
                    col = (
                        ["", "m7", "adaptive_full", "adaptive"]
                        if adaptive
                        else ["", "m7", "full", "cv"]
                    )[j]
                    a.set_xlabel(
                        f"Core {row[col + '_core']:.1f}   Ring {row[col + '_ring']:.1f}"
                    )
                if k == 0:
                    a.set_title(
                        [
                            "Science",
                            "Released m7",
                            "Adaptive fit" if adaptive else "Full-pixel fit",
                            "Withheld pixels",
                        ][j],
                        fontweight="bold",
                    )
            cb = fig.colorbar(
                ax[k, -1].images[0], ax=ax[k, -1], fraction=0.048, pad=0.04
            )
            cb.set_ticks(
                [-rn.vmax, 0, rn.vmax],
                labels=[f"−{rn.vmax:.0f}", "0", f"+{rn.vmax:.0f}"],
            )
            cb.set_label("MJy/sr")
        fig.savefig(out / ("scene_" + which + ".png"), dpi=180)
        plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    main(p.parse_args().output)
