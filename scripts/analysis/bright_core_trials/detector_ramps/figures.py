"""Generate same-stretch image comparisons and a stratified outcome table."""

from config import FILTER

import csv
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import AsinhNorm
from measure import HERE

filt = "F480M" if FILTER == "F480M" else "F212N"


def main():
    data = np.genfromtxt(HERE / "official_m7_projection.csv", names=True, delimiter=",")
    bundle = np.load(HERE / "official_m7_projection.npz")
    ids = np.where(
        (data["complete"] == 1) & (data["peak"] > (500 if filt == "F480M" else 7000))
    )[0]
    gains = 1 - data["same_sci_core"][ids] / data["m7_core"][ids]
    ordered = ids[np.argsort(gains)]

    def figure(ids, filename, title, labels):
        fig, ax = plt.subplots(
            len(ids),
            5,
            squeeze=False,
            figsize=(12.7, 2.55 * len(ids) + 1.05),
            layout="constrained",
        )
        fig.suptitle(title, fontsize=15, fontweight="bold")
        heads = [
            "Released science",
            "Released m7",
            "Fixed native ePSF",
            "Field-calibrated ePSF",
            "Held-out integrations",
        ]
        keys = ["science", "m7", "same_fixed", "same_sci", "hold_field"]
        for i, (j, lab) in enumerate(zip(ids, labels)):
            row = data[j]
            sci = bundle["science"][j]
            scale = (
                610 if filt == "F212N" and row["star"] == 0 else 3.5 * row["m7_core"]
            )
            for k, key in enumerate(keys):
                axes = ax[i, k]
                im = bundle[key][j]
                axes.set_xticks([])
                axes.set_yticks([])
                axes.tick_params(length=0)
                if k == 0:
                    axes.imshow(
                        im,
                        cmap="gray",
                        origin="lower",
                        norm=AsinhNorm(
                            linear_width=max(1, row["peak"] * 0.02),
                            vmin=np.nanpercentile(sci, 10),
                            vmax=np.nanmax(sci),
                        ),
                        interpolation="nearest",
                    )
                    axes.set_ylabel(
                        lab + "\n" + str((int(row["x"]), int(row["y"]))), fontsize=10
                    )
                    axes.set_xlabel(f"Peak {row['peak']:,.0f}", fontsize=10)
                else:
                    axes.imshow(
                        im,
                        origin="lower",
                        cmap="RdBu_r",
                        norm=AsinhNorm(linear_width=scale / 7, vmin=-scale, vmax=scale),
                        interpolation="nearest",
                    )
                    corecol = [
                        "",
                        "m7_core",
                        "same_fixed_core",
                        "same_sci_core",
                        "hold_field_core",
                    ][k]
                    axes.set_xlabel(f"Core RMS {row[corecol]:.1f}", fontsize=10)
                if i == 0:
                    axes.set_title(heads[k], fontsize=11)
            ax[i, 4].set_ylabel(f"Residual scale\n±{scale:.0f} MJy/sr", fontsize=9)
            ax[i, 4].yaxis.set_label_position("right")
        fig.savefig(HERE / filename, dpi=150, facecolor="white")
        plt.close(fig)

    if filt == "F212N":
        figure(
            [np.where(data["star"] == 0)[0][0]],
            "marked_release.png",
            "F212N · same released science image, new detector-fit models",
            ["o135"],
        )
    ranks = [
        0,
        round((len(ordered) - 1) * 0.25),
        round((len(ordered) - 1) * 0.5),
        round((len(ordered) - 1) * 0.75),
        len(ordered) - 1,
    ]
    figure(
        ordered[ranks],
        "bright_gallery.png",
        f"{filt} · complete-context bright stars ranked by released-image core gain",
        ["Worst", "25th percentile", "Median", "75th percentile", "Best"],
    )
    rows = []
    for name, select in [
        ("complete bright", ids),
        ("all complete", np.where(data["complete"] == 1)[0]),
    ]:
        a = data[select]
        for method in [
            "transfer",
            "native_fixed",
            "native_field",
            "hold_field",
            "same_fixed",
            "same_sci",
        ]:
            for zone in ["core", "ring"]:
                metric = method + "_" + zone
                if metric not in a.dtype.names:
                    continue
                g = 1 - a[metric] / a["m7_" + zone]
                rows.append(
                    dict(
                        sample=name,
                        method=method,
                        zone=zone,
                        count=len(a),
                        improved=np.sum(g > 0),
                        gain10=np.percentile(g, 10),
                        gain50=np.median(g),
                        gain90=np.percentile(g, 90),
                    )
                )
    with (HERE / "summary.csv").open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
