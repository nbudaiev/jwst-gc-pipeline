"""Check the independent F480M secondaries against higher-resolution F212N peaks."""

import argparse
import csv
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from color_neighbors import nearby


def run(data, companions, out):
    base = "jw10678-o135_t001_nircam_clear-"
    pairs = []
    with (
        fits.open(data / (base + "f480m-merged_i2d.fits")) as l,
        fits.open(data / (base + "f212n-merged_i2d.fits")) as s,
        fits.open(
            data
            / (
                base
                + "f212n-merged_resbgsub_hybpsf_m7_daophot_basic_mergedcat_residual_i2d.fits"
            )
        ) as m,
    ):
        lw = WCS(l["SCI"].header).celestial
        sw = WCS(s["SCI"].header).celestial, s["SCI"].data, m["SCI"].data, s["ERR"].data
        with companions.open() as f:
            rows = list(csv.DictReader(f))
        for row in rows:
            if not int(row["candidate"]) or not 1.8 <= float(row["separation"]) <= 5.5:
                continue
            x, y = float(row["x"]), float(row["y"])
            dx, dy = float(row["dx"]), float(row["dy"])
            loc = nearby(*lw.pixel_to_world_values(x, y), sw, lw)
            q = {
                "x": x,
                "y": y,
                "dx": dx,
                "dy": dy,
                "sep": row["separation"],
                "sw_peaks": len(loc),
            }
            for angle in (0, 90, 180, 270):
                a = np.deg2rad(angle)
                u, v = dx * np.cos(a) - dy * np.sin(a), dx * np.sin(a) + dy * np.cos(a)
                q[f"distance_{angle}"] = min(
                    [np.hypot(i - u, j - v) for i, j in loc], default=np.inf
                )
            pairs.append(q)
    with out.open("w") as f:
        w = csv.DictWriter(f, fieldnames=pairs[0])
        w.writeheader()
        w.writerows(pairs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data-dir", "companions", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    a = p.parse_args()
    run(a.data_dir, a.companions, a.out)
