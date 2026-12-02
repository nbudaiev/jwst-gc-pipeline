"""Compare two independent re-rendering methods on identical selected star pixels."""

import argparse
import csv
from pathlib import Path

import numpy as np
from astropy.io import fits
from scene_data import sky_plane
from scene_model import CORE, RING


def run(a):
    rows = []
    for filt in ("F212N", "F480M"):
        scene = {}
        for setname, path in [
            ("development", a.scenes / f"{filt}_scenes.fits"),
            ("independent", a.blind / f"{filt}_blind.fits"),
        ]:
            with fits.open(path) as h:
                for j, t in enumerate(h["TARGETS"].data):
                    key = int(t["obs"]), int(t["x"]), int(t["y"])
                    assert key not in scene
                    scene[key] = (
                        setname,
                        h["M7"].data[j] - h["SKY"].data[j],
                        h["ADAPT_ALL"].data[j] - h["SKY"].data[j],
                        h["ADAPT_CV"].data[j] - h["SKY"].data[j],
                    )
        for obs in (68, 118, 135):
            if obs == 135:
                out = a.ramps if filt == "F212N" else a.ramps / filt
                with np.load(out / "official_m7_projection.npz") as d:
                    native = d["same_sci"].copy()
                    release = d["m7"].copy()
                with (out / "official_m7_projection.csv").open() as h:
                    cat = list(csv.DictReader(h))
                use = [
                    int(t["complete"])
                    and float(t["peak"]) > (7000 if filt == "F212N" else 500)
                    for t in cat
                ]
            else:
                stem = f"{obs:03}_{filt}"
                with (a.cross / (stem + ".csv")).open() as h:
                    cat = list(csv.DictReader(h))
                with np.load(a.cross / (stem + ".npz")) as d:
                    planes = list(d["planes"])
                    imgs = d["images"]
                    data = imgs[:, planes.index("SCI")]
                    projected = imgs[:, planes.index("PROJECTED_SCI")]
                    residual = imgs[:, planes.index("FRAME_PEERS")]
                    native = data - projected + residual
                    release = imgs[:, planes.index("M7")]
                    native = np.asarray([im - sky_plane(im)[0] for im in native])
                    release = np.asarray([im - sky_plane(im)[0] for im in release])
                use = [int(t["context_complete"]) and int(t["bright"]) for t in cat]
            for j, t in enumerate(cat):
                key = obs, int(t["x"]), int(t["y"])
                if key not in scene or not use[j]:
                    continue
                name, m7, post, cv = scene[key]
                if not np.allclose(release[j][CORE], m7[CORE], rtol=0.001, atol=0.015):
                    raise ValueError(f"Different release baseline at {key}")
                n = native[j]
                # Pre-specified 50:50 blend, no selection using the target residual.
                row = {
                    "obs": obs,
                    "filt": filt,
                    "x": key[1],
                    "y": key[2],
                    "sample": name,
                }
                for label, im in [
                    ("m7", m7),
                    ("post", post),
                    ("post_cv", cv),
                    ("native", n),
                    ("blend", (n + post) / 2),
                ]:
                    for k, mask in [("core", CORE), ("ring", RING)]:
                        row[label + "_" + k] = np.sqrt(np.mean(im[mask] ** 2))
                rows.append(row)
    with a.out.open("w") as h:
        w = csv.DictWriter(h, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("scenes", "blind", "cross", "ramps", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    run(p.parse_args())
