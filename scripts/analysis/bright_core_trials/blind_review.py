"""Make equal-stretch comparison figures and an offline browser for new patches."""

import argparse
import json
from base64 import b64encode
from pathlib import Path

import numpy as np
from astropy.io import fits
from matplotlib import pyplot as plt


def encode(a):
    return b64encode(np.ascontiguousarray(a).tobytes()).decode("ascii")


def review(out):
    saved = {}
    records = []
    for filt in ("F212N", "F480M"):
        with fits.open(out / f"{filt}_blind.fits") as h:
            tab = h["TARGETS"].data.copy()
            sc = h["SCI"].data.copy()
            sky = h["SKY"].data.copy()
            images = np.stack(
                [h[k].data - sky for k in ("M7", "ADAPT_ALL", "ADAPT_CV")], axis=1
            )
            saved[filt] = (tab, images)
        for row, img, source in zip(tab, images, sc):
            # Quantize only the browser display. FITS retain linear brightness.
            scale = float(max(np.max(abs(img)) / 30000, 1e-7))
            bit = encode(np.round(img / scale).astype("<i2"))
            bg = np.percentile(source, 20)
            src = np.arcsinh(
                20 * np.maximum(source - bg, 0) / max(1e-5, source.max() - bg)
            )
            g = encode(np.rint(255 * src / np.arcsinh(20)).clip(0, 255).astype("u1"))
            values = [
                row[k]
                for k in (
                    "m7_core",
                    "adaptive_full_core",
                    "adaptive_core",
                    "m7_ring",
                    "adaptive_full_ring",
                    "adaptive_ring",
                    "formal_core",
                    "peak",
                )
            ]
            records.append(
                {
                    "f": filt,
                    "o": str(row["obs"]),
                    "p": int(row["patch"]),
                    "x": int(row["x"]),
                    "y": int(row["y"]),
                    "data": bit,
                    "sc": g,
                    "unit": scale,
                    "m": [round(float(z), 4) for z in values],
                    "c": int(row["crowded"]),
                    "h": int(row["above_range"]),
                }
            )
    for tail in (False, True):
        fig, axes = plt.subplots(3, 6, figsize=(12, 6.65), layout="constrained")
        for col, filt in enumerate(saved):
            tab, images = saved[filt]
            gain = 1 - tab["adaptive_core"] / tab["m7_core"]
            for n, obs in enumerate(("068", "118", "135")):
                ids = np.where(np.array([str(o).zfill(3) == obs for o in tab["obs"]]))[
                    0
                ]
                if tail:
                    j = ids[np.argmin(gain[ids])]
                else:
                    # Nearest to the observation median among typical brightnesses.
                    q = np.percentile(tab["peak"][ids], [25, 75])
                    mid = ids[(tab["peak"][ids] >= q[0]) & (tab["peak"][ids] <= q[1])]
                    j = mid[np.argmin(abs(gain[mid] - np.median(gain[ids])))]
                lim = 3 * tab["m7_core"][j]
                for k, metric in enumerate(
                    ("m7_core", "adaptive_full_core", "adaptive_core")
                ):
                    ax = axes[n, col * 3 + k]
                    ax.imshow(
                        images[j, k],
                        origin="lower",
                        cmap="RdBu_r",
                        vmin=-lim,
                        vmax=lim,
                        interpolation="nearest",
                    )
                    ax.set(xticks=[], yticks=[])
                    for sp in ax.spines.values():
                        sp.set_visible(False)
                    if n == 0:
                        ax.set_title(
                            f"{filt}\n"
                            + ["Released m7", "After", "Held-out pixels"][k],
                            fontsize=11,
                        )
                    ax.set_xlabel(f"{tab[metric][j]:.1f}", fontsize=10)
                    if k == 0:
                        ax.set_ylabel(
                            f"o{obs} · ±{lim:.0f}\n({tab['x'][j]}, {tab['y'][j]})",
                            fontsize=9,
                        )
        fig.supxlabel(
            "Core RMS in MJy/sr. Each triplet uses the same linear residual scale.",
            fontsize=11,
        )
        fig.savefig(
            out / ("new_worst.png" if tail else "new_typical.png"),
            dpi=165,
            bbox_inches="tight",
        )
        plt.close(fig)
    template = Path(__file__).with_name("blind_viewer.html").read_text()
    (out / "new_stars.html").write_text(
        template.replace("__DATA__", json.dumps(records, separators=(",", ":")))
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    review(p.parse_args().out)
