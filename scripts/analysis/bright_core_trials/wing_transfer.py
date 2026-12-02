"""Test target-independent F480M halo predictions beyond the compact core.

Predict the annulus from disjoint calibration stars. Iterate robust local fits
with the *rendered* source brightness, phase and PSF shape as predictors. This
keeps the wing prediction fixed if an uncatalogued source is added to the sky.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from astropy.io import fits
from scene_data import extract
from scene_model import RAD, RING, peer_features


def trial(data_dirs, coords, scenes, out):
    out.mkdir(exist_ok=True, parents=True)
    filt = "F480M"
    cache, labels, _ = extract(filt, data_dirs, coords)
    _sci, models, resids, _errs, skies, _blank = cache.transpose(1, 0, 2, 3)
    # All conditioning variables come from the catalogue render SCI minus M7.
    scale = models[:, 10, 10].copy()
    labs = labels.copy()
    labs[:, 7] = scale
    features = peer_features(models, labs)
    feature_scale = np.r_[0.7, 0.6, 0.6, np.full(9, 0.30)]
    weight = np.clip(RAD - 3.5, 0, 1) * np.clip(8 - RAD, 0, 1)
    with fits.open(scenes / f"{filt}_scenes.fits") as h:
        cat = h["TARGETS"].data
        checked = h["WITHHELD"].data.copy()
    rows = []
    predictions = []
    for t, i in enumerate(np.flatnonzero(labels[:, -1])):
        obs, _, x, y = labels[i, :4]
        assert (cat[t]["x"], cat[t]["y"]) == (x, y)
        far = (abs(labels[:, 2] - x) > 64) | (abs(labels[:, 3] - y) > 64)
        ref = np.where((labels[:, 0] == obs) & far)[0]
        difference = (features[ref] - features[i]) / feature_scale
        dist = np.linalg.norm(difference, axis=1)
        k = min(160, len(ref))
        sel = np.argpartition(dist, k - 1)[:k]
        d = difference[sel]
        w = np.exp(-0.5 * (dist[sel] / max(1.0, np.median(dist[sel]))) ** 2)
        vals = resids[ref[sel]] / scale[ref[sel], None, None]
        med = np.median(vals, axis=0)
        mad = np.maximum(0.0002, 1.4826 * np.median(abs(vals - med), axis=0))
        # Independent local linear fit in phase and brightness. The clipped
        # response limits the influence of off-axis stars among the references.
        a = np.column_stack((np.ones(k), d[:, :3]))
        gram = (a.T * w) @ a + np.diag([0.01, 4, 4, 4])
        lin = (
            np.linalg.solve(gram, a.T * w)[0]
            @ np.clip(vals, med - 2.5 * mad, med + 2.5 * mad).reshape(k, -1)
        ).reshape(RAD.shape)
        # Evaluate a centrosymmetric alternative about the integer data peak.
        sym = (lin + lin[::-1, ::-1]) / 2
        preds = [v * scale[i] * weight for v in (med, lin, sym)]
        predictions.append(preds)
        old = resids[i]
        cval = checked[t] - skies[i]
        row = {"obs": int(obs), "x": int(x), "y": int(y), "peak": labels[i, 7]}
        for zone, mask in [
            ("ring", RING),
            ("wing", (RAD >= 4.75) & (RAD <= 7)),
            ("outer", (RAD > 7) & (RAD <= 8)),
        ]:
            for name, p in zip(
                ("m7", "compact", "median", "linear", "symmetric"),
                [old, cval, *[cval - v for v in preds]],
            ):
                row[name + "_" + zone] = np.sqrt(np.mean(p[mask] ** 2))
        rows.append(row)
    with (out / "F480M_wings.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    np.savez_compressed(
        out / "F480M_wings.npz", predictions=np.array(predictions, dtype="f4")
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, nargs="+", required=True)
    p.add_argument(
        "--positions",
        type=Path,
        default=None,
    )
    p.add_argument("--scenes", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    trial(a.data_dir, a.positions, a.scenes, a.out)
