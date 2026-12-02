"""Report held-out bright-star results with resampling at the patch level."""

import argparse
import csv
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt


def summary(out):
    rng = np.random.default_rng(384051)
    rows = []
    fig, axs = plt.subplots(2, 2, figsize=(9.0, 6.5), layout="constrained")
    for lef, f in enumerate(("F212N", "F480M")):
        a = np.genfromtxt(
            out / f"{f}_blind.csv",
            delimiter=",",
            names=True,
            dtype=None,
            encoding="utf8",
        )
        for key, z in (
            [("all", np.ones(len(a), bool))]
            + [(f"o{o:03}", a["obs"] == o) for o in (68, 118, 135)]
            + [
                ("above initial brightness range", a["above_range"] == 1),
                ("crowded", a["crowded"] == 1),
            ]
        ):
            b = a[z]
            all_gain = 1 - b["adaptive_core"] / b["m7_core"]
            blocks = [
                [
                    all_gain[(b["obs"] == o) & (b["patch"] == p)]
                    for p in np.unique(b["patch"][b["obs"] == o])
                ]
                for o in np.unique(b["obs"])
            ]
            boot = [
                np.median(
                    np.concatenate(
                        [
                            group[ix]
                            for group in blocks
                            for ix in rng.integers(0, len(group), len(group))
                        ]
                    )
                )
                for _ in range(1200)
            ]
            rows.append(
                {
                    "filt": f,
                    "group": key,
                    "n": len(b),
                    "improved": sum(all_gain > 0),
                    "regress_gt10": sum(all_gain < -0.1),
                    "core_gain": np.median(all_gain),
                    "lo": np.quantile(boot, 0.025),
                    "hi": np.quantile(boot, 0.975),
                    "m7_median": np.median(b["m7_core"]),
                    "new_median": np.median(b["adaptive_core"]),
                    "ring_gain": np.median(1 - b["adaptive_ring"] / b["m7_ring"]),
                    "guard_gain": np.median(
                        1 - b["adaptive_guard_center"] / b["m7_center"]
                    ),
                    "core_over_err": np.median(b["adaptive_core"] / b["formal_core"]),
                }
            )
        ax = axs[0, lef]
        for o, color in zip((68, 118, 135), ("#416c99", "#aa5139", "#367b62")):
            sub = a[a["obs"] == o]
            ax.scatter(
                sub["m7_core"],
                sub["adaptive_core"],
                s=9,
                alpha=0.5,
                label=f"o{o:03}",
                color=color,
                edgecolors="none",
            )
        lo = min(a["m7_core"].min(), a["adaptive_core"].min()) * 0.8
        hi = max(a["m7_core"].max(), a["adaptive_core"].max()) * 1.2
        ax.plot([lo, hi], [lo, hi], lw=1, c=".25", ls="--")
        ax.set(
            xscale="log",
            yscale="log",
            xlim=(lo, hi),
            ylim=(lo, hi),
            xlabel="Released m7 core RMS (MJy/sr)",
            ylabel="Withheld core RMS (MJy/sr)",
            title=f"{f} · {len(a)} new stars",
        )
        ax.legend(frameon=False, fontsize=8)
        ax = axs[1, lef]
        for field, label, col in [
            ("m7_core", "Released m7", "#636b73"),
            ("adaptive_core", "Withheld prediction", "#347858"),
        ]:
            q = np.sort(a[field] / a["formal_core"])
            ax.step(
                q,
                np.arange(1, len(q) + 1) / len(q),
                color=col,
                where="post",
                label=label,
            )
        ax.set(
            xscale="log",
            xlabel="Core RMS / formal core uncertainty",
            ylabel="Fraction of stars",
            ylim=(0, 1.01),
        )
        ax.axvline(1, color=".5", ls=":")
        ax.legend(frameon=False, fontsize=8)
    fig.savefig(out / "population.png", dpi=170)
    plt.close(fig)
    with (out / "population.csv").open("w") as h:
        writer = csv.DictWriter(h, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    summary(p.parse_args().out)
