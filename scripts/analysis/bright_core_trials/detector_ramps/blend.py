"""Spatially held-out mixture of the released and alternate science residuals.

A single scalar has a clear interpretation: a convex fraction of the candidate
model. Learn it from independent stars using only the original residual strength
in noise units, brightness and degree of raw saturation as target features.
A one-pixel taper at radius 3 preserves catalogue subtraction farther out.
"""

import csv
import numpy as np
from measure import HERE


def main():
    a = np.genfromtxt(HERE / "official_m7_projection.csv", delimiter=",", names=True)
    z = np.load(HERE / "official_m7_projection.npz")
    m = z["m7"]
    n = z["same_sci"]
    yy, xx = np.mgrid[-10:11, -10:11]
    r = np.hypot(xx, yy)
    core = r <= 3
    ring = (r > 3) & (r <= 7)
    taper = np.clip(4 - r, 0, 1)
    valid = (a["complete"] == 1) & (a["noise_core"] > 0)
    feature = np.column_stack(
        [
            np.log(np.maximum(a["m7_core"] / a["noise_core"], 0.1)) / 0.65,
            np.log(a["peak"]) / 1.1,
            1.3 * np.clip(a["raw_fraction"] - 0.8, 0, 0.5),
        ]
    )
    ix = np.digitize(a["x"], np.percentile(a["x"][valid], [25, 50, 75]))
    iy = np.digitize(a["y"], np.percentile(a["y"][valid], [25, 50, 75]))
    fold = (ix + 2 * iy) % 4
    rows = []
    for j in np.flatnonzero(valid):
        pool = np.flatnonzero(
            valid
            & (fold != fold[j])
            & (np.hypot(a["x"] - a["x"][j], a["y"] - a["y"][j]) > 30)
        )
        dist = np.sum((feature[pool] - feature[j]) ** 2, axis=1)
        ids = pool[np.argsort(dist)[:30]]
        if len(ids) < 12:
            continue
        old = m[ids][:, core]
        delta = (n - m)[ids][:, core]
        scale = a["m7_core"][ids, None]
        # Each star has equal weight in fractional squared error. Outliers of
        # the proposed fit cannot dominate by being orders of magnitude worse.
        q = np.sum((delta / scale) ** 2, axis=1)
        p = -np.sum(old * delta / scale**2, axis=1)
        w = 1 / np.maximum(q, 1.0)
        alpha = np.clip(np.sum(w * p) / np.sum(w * q), 0, 1)
        mixed = m[j] + alpha * taper * (n[j] - m[j])
        rows.append(
            dict(
                star=int(a["star"][j]),
                fold=int(fold[j]),
                weight=alpha,
                peak=a["peak"][j],
                baseline_core=a["m7_core"][j],
                mix_core=np.sqrt(np.mean(mixed[core] ** 2)),
                full_core=a["same_sci_core"][j],
                baseline_ring=a["m7_ring"][j],
                mix_ring=np.sqrt(np.mean(mixed[ring] ** 2)),
            )
        )
    with (HERE / "blend.csv").open("w", newline="") as fp:
        wr = csv.DictWriter(fp, fieldnames=rows[0])
        wr.writeheader()
        wr.writerows(rows)


if __name__ == "__main__":
    main()
