"""Illustrate the three largest initial F480M regressions with the new scene fit."""

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import AsinhNorm
from measure import HERE


def main():
    tab = np.genfromtxt(HERE / "companion_scene.csv", names=True, delimiter=",")
    orig = np.load(HERE / "official_m7_projection.npz")
    alt = np.load(HERE / "companion_scene.npz")
    index = {v: j for j, v in enumerate(orig["star"])}
    worst = np.argsort(tab["one_core"] / tab["m7_core"])[::-1][:3]
    fig, axes = plt.subplots(3, 4, figsize=(10.4, 8.7), layout="constrained")
    fig.suptitle(
        "F480M · three largest regressions from fitting a single star",
        fontsize=15,
        fontweight="bold",
    )
    titles = ["Released science", "Released m7", "One-star fit", "Two-source fit"]
    for i, j in enumerate(worst):
        a = tab[j]
        k = index[a["star"]]
        scale = 4 * a["m7_core"]
        for c, v in enumerate(
            [orig["science"][k], orig["m7"][k], orig["same_sci"][k], alt["residual"][j]]
        ):
            ax = axes[i, c]
            ax.set_xticks([])
            ax.set_yticks([])
            if not c:
                ax.imshow(
                    v,
                    origin="lower",
                    cmap="gray",
                    norm=AsinhNorm(
                        linear_width=0.025 * a["peak"],
                        vmin=np.nanpercentile(v, 10),
                        vmax=np.nanmax(v),
                    ),
                    interpolation="nearest",
                )
            else:
                ax.imshow(
                    v,
                    origin="lower",
                    cmap="RdBu_r",
                    norm=AsinhNorm(linear_width=scale / 7, vmin=-scale, vmax=scale),
                    interpolation="nearest",
                )
            if not i:
                ax.set_title(titles[c])
            ax.set_xlabel(
                [
                    f"({int(a['x'])}, {int(a['y'])})",
                    f"Core RMS {a['m7_core']:.2f}",
                    f"Core RMS {a['one_core']:.2f}",
                    f"Core RMS {a['two_core']:.2f}",
                ][c]
            )
        axes[i, 0].set_ylabel(
            f"Secondary\n{a['separation']:.2f} px · {100 * a['flux_ratio']:.0f}% flux",
            fontsize=10,
        )
        axes[i, -1].set_ylabel(f"Shared stretch\n±{scale:.1f} MJy/sr", fontsize=9)
        axes[i, -1].yaxis.set_label_position("right")
    fig.savefig(HERE / "blend_failures.png", dpi=150, facecolor="white")


if __name__ == "__main__":
    main()
