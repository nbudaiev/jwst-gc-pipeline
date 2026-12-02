"""Validate protected native FITS against per-star metrics and generate comparisons."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from scene_data import sky_plane
from scene_gallery import norm
from scene_model import CORE, RING


def figure(out, examples, title):
    fig, axes = plt.subplots(
        len(examples),
        4,
        figsize=(10, 2.58 * len(examples)),
        layout="constrained",
        squeeze=False,
    )
    for i, (row, images, why) in enumerate(examples):
        raw, *resid = images
        rn = norm(resid[0])
        sn = norm(raw, True)
        for j, a in enumerate(axes[i]):
            a.imshow(
                images[j],
                origin="lower",
                interpolation="nearest",
                cmap="gray" if j == 0 else "RdBu_r",
                norm=sn if j == 0 else rn,
            )
            a.set_xticks([])
            a.set_yticks([])
            if j == 0:
                a.set_ylabel(
                    f"{row['filter']} · o{int(row['obs']):03}\n({row['x']}, {row['y']})"
                )
                a.set_xlabel(why)
            else:
                name = ["", "m7", "protected", "protected_held"][j]
                a.set_xlabel(
                    f"Core {row[name + '_core']:.1f}   Ring {row[name + '_ring']:.1f}"
                )
            if i == 0:
                a.set_title(
                    [
                        "Science",
                        "Released m7",
                        "Protected native fit",
                        "Held-out dither",
                    ][j],
                    fontweight="bold",
                )
        cb = fig.colorbar(
            axes[i, -1].images[0], ax=axes[i, -1], fraction=0.046, pad=0.04
        )
        cb.set_ticks(
            [-rn.vmax, 0, rn.vmax], labels=[f"−{rn.vmax:.0f}", "0", f"+{rn.vmax:.0f}"]
        )
        cb.set_label("MJy/sr")
    fig.savefig(out / (title + ".png"), dpi=170)
    plt.close(fig)


def main(out):
    rows = []
    pick = {"F212N": [], "F480M": []}
    shots = {}
    for path in sorted(out.glob("*_bright.fits")):
        with fits.open(path, checksum=True) as h:
            h.verify("exception")
            t = h["TARGETS"].data
            filt = h[0].header["FILTER"]
            obs = h[0].header["OBSNUM"]
            if "protected_gain" not in t.names:
                continue
            scored = np.isfinite(t["protected_gain"])
            ii = np.flatnonzero(scored)
            if not len(ii):
                continue
            for name, plane in [
                ("m7", "M7"),
                ("protected", "PROTECTED"),
                ("protected_held", "PROTECTED_HELD"),
            ]:
                a = np.asarray(
                    [v - sky_plane(v.astype(float))[0] for v in h[plane].data[ii]]
                )
                for key, reg in [("core", CORE), ("ring", RING)]:
                    np.testing.assert_allclose(
                        np.sqrt(np.mean(a[:, reg] ** 2, axis=1)),
                        t[name + "_" + key][ii],
                        rtol=1e-5,
                        atol=2e-5,
                    )
            assert (
                h["CONTEXT_MATCH"].data[ii][
                    :, np.hypot(*np.mgrid[-10:11, -10:11]) <= 10
                ]
                == 1
            ).all()
            ss = t[ii]
            r = {
                "obs": obs,
                "filter": filt,
                "bright_complete": len(ii),
                "improved": int(sum(ss["protected_gain"] > 0)),
                "held_improved": int(sum(ss["protected_held_gain"] > 0)),
                "has_saturated_rate": int(sum(ss["satflag_exposures"] > 0))
                if "satflag_exposures" in t.names
                else "",
            }
            values = {
                k: ss[k]
                for k in (
                    "m7_core",
                    "protected_core",
                    "protected_held_core",
                    "m7_ring",
                    "protected_ring",
                    "protected_held_ring",
                    "protected_gain",
                    "protected_held_gain",
                    "raw_closure_frac",
                    "raw_noadjust_frac",
                    "weight_median_ratio",
                    "dither_astrometry_median",
                )
            }
            values["ring_gain"] = 1 - ss["protected_ring"] / ss["m7_ring"]
            for method in (
                "fixed",
                "field",
                "flex",
                "protected",
                "protected_held",
                "m7_delta",
            ):
                for sep in (2, 5):
                    k = f"{method}_throughput_{sep}px"
                    values[k] = ss[k]
            for key, v in values.items():
                for suffix, quant in [("p10", 0.1), ("median", 0.5), ("p90", 0.9)]:
                    r[key + "_" + suffix] = np.nanquantile(v, quant)
            rows.append(r)
            j = ii[
                np.argmin(abs(ss["protected_gain"] - np.median(ss["protected_gain"])))
            ]

            def selected(idx, reason, h=h, t=t):
                meta = {k: t[idx][k] for k in t.names}
                imgs = [h["SCI"].data[idx].copy()]
                for name in ("M7", "PROTECTED", "PROTECTED_HELD"):
                    a = h[name].data[idx].astype(float)
                    imgs.append(a - sky_plane(a)[0])
                return meta, imgs, reason

            pick[filt].append(selected(j, "Median core gain"))
            target = np.flatnonzero(
                (t["x"] == (7577 if filt == "F212N" else 3737))
                & (t["y"] == (1660 if filt == "F212N" else 779))
            )
            if len(target) and str(obs) == "135":
                shots[filt] = selected(
                    target[0],
                    "Screenshot star" if filt == "F212N" else "Same sky position",
                )
    for filt, examples in pick.items():
        if examples:
            if filt in shots:
                examples = [shots[filt], *examples]
                figure(
                    out, [shots[filt]], "native_protected_" + filt.lower() + "_target"
                )
            figure(out, examples, "native_protected_" + filt.lower())
    with (out / "protected_summary.csv").open("w", newline="") as h:
        w = csv.DictWriter(h, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    main(ap.parse_args().output)
