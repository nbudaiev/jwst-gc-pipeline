"""Evaluate nested-gated, analytic and empirical alternatives on the same bright sample."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scene_data import extract
from scene_model import (
    CORE,
    FOLDS,
    RAD,
    RING,
    XX,
    YY,
    ZONE,
    calibration,
    neighbor_terms,
    peer_features,
    physical,
    predict,
    source_design,
)
from scipy import ndimage


def radial_modes(cx, cy):
    x, y = XX - cx, YY - cy
    r2 = x * x + y * y
    a, b, c = [np.exp(-r2 / (2 * w * w)) for w in (0.8, 1.35, 2.0)]
    # The differences of Gaussians redistribute flux between core and wings.
    return np.stack(
        (
            a,
            a - b * a.sum() / b.sum(),
            b - c * b.sum() / c.sum(),
            x * b,
            y * b,
            (x * x - y * y) * b,
            x * y * b,
        ),
        axis=-1,
    )[ZONE] * np.array([0.035, 0.05, 0.025, 0.025, 0.025, 0.012, 0.02])


def run(filt, dirs, coords, out):
    ims, labels, _aux = extract(filt, dirs, coords)
    _raw, models, res, errs, _skies, _blanks = ims.transpose(1, 0, 2, 3)
    labels[:, 7] = models[:, 10, 10]
    features = peer_features(models, labels)
    xg, yg = XX[ZONE], YY[ZONE]
    distance2 = (xg[:, None] - xg) ** 2 + (yg[:, None] - yg) ** 2
    kernel = np.linalg.cholesky(np.exp(-0.5 * distance2 / 0.8**2))
    rows = []
    for i in np.where(labels[:, -1])[0]:
        obs, _patch, x, y, cx, cy, _amp, peak, noise, _ = labels[i]
        remote = np.where(labels[:, 0] != obs)[0]
        close = np.where(
            (labels[:, 0] == obs)
            & ((abs(x - labels[:, 2]) > 64) | (abs(y - labels[:, 3]) > 64))
        )[0]
        selected = source_design(filt, close, res, models, features, i, labels, errs[i])
        md, B, sd, N, ps = selected
        phys = physical(models[i] / peak)
        opts = {
            "local_scene": selected,
            "local_free_mean": (md, np.column_stack((B, md)), sd, N, ps),
            "local_radial": (
                md,
                radial_modes(cx, cy) * np.clip(4.75 - RAD[ZONE], 0, 1)[:, None],
                sd,
                N,
                ps,
            ),
            "flux_centroid": (md * 0, phys, sd, None, ps),
        }
        amplitude = (
            0.04 * np.sqrt(np.clip(ps[ZONE], 0.001, 2)) * np.clip(6 - RAD[ZONE], 0, 1)
        )
        source_field = amplitude[:, None] * kernel
        opts["zero_mean_kernel"] = (md * 0, source_field, sd, N, ps)
        opts["local_mean_kernel"] = (md, source_field, sd, N, ps)
        for name, ref in [("remote", remote), ("local", close)]:
            mu, b, scatter, p = calibration(ref, res, models, features, i, labels)
            unc = np.sqrt((errs[i, ZONE] / peak) ** 2 + (noise / peak) ** 2 + 0.0008**2)
            nr = neighbor_terms(p)
            for method, window, noise_floor, neigh in [
                ("unprotected", 7.0, 0, None),
                ("unweighted_wings", 7.0, 0, nr),
                ("calibrated", 7.0, 1, nr),
                ("compact", 4.75, 1, nr),
            ]:
                taper = np.clip(window - RAD[ZONE], 0, 1)
                opts[name + "_" + method] = (
                    mu * taper,
                    np.column_stack((b, 0.4 * phys)) * taper[:, None],
                    np.hypot(unc, noise_floor * scatter),
                    neigh,
                    p,
                )
        d = res[i] / peak
        row = {"filter": filt, "obs": int(obs), "x": int(x), "y": int(y)}
        mean_image = np.zeros_like(d)
        mean_image[ZONE] = md
        for key, zone in [("core", CORE), ("ring", RING)]:
            row["peer_cos_" + key] = np.sum((mean_image * d)[zone]) / max(
                1e-10, np.linalg.norm(mean_image[zone]) * np.linalg.norm(d[zone])
            )
            row["peer_amplitude_ratio_" + key] = np.linalg.norm(mean_image[zone]) / max(
                1e-10, np.linalg.norm(d[zone])
            )
        predicted = {"local_peer_only": mean_image}
        rng = np.random.default_rng([10678, int(obs), int(x), int(y)])
        angle = rng.uniform(0, 2 * np.pi)
        dx, dy = 2 * np.cos(angle), 2 * np.sin(angle)
        inj = 0.03 * ndimage.shift(ndimage.gaussian_filter(ps, 0.42), (dy, dx))
        aperture = np.hypot(XX - cx - dx, YY - cy - dy) < 2.5
        for name, design in opts.items():
            pr = np.zeros_like(d)
            for k in range(4):
                test = FOLDS == k
                pr[test] = predict(d, design, ~test)[test]
            predicted[name] = pr
            if name.endswith("kernel") or name == "local_scene":
                # Here the local template is used for quick comparative injections.
                # scene_run.py uses a separate observation for its main throughput test.
                mean, cols, uncertainty, neigh, pref = design
                response = predict(
                    inj, (mean * 0, cols, uncertainty, neigh, pref), ZONE
                )
                row[name + "_matched_t2"] = np.sum(
                    (inj - response)[aperture] * inj[aperture]
                ) / np.sum(inj[aperture] ** 2)
        # Within each withheld fold, a second validation on the remaining folds
        # estimates whether the fit is stable enough to use on this star.
        for tol in (1.0, 0.9, 0.75, 0.6):
            pr = np.zeros_like(d)
            for j in range(4):
                train = FOLDS != j
                nested = np.zeros_like(d)
                for k in range(4):
                    seen = (FOLDS == k) & train
                    if seen.any():
                        nested[seen] = predict(d, selected, train & ~seen)[seen]
                region = train & CORE
                ratio = np.linalg.norm((d - nested)[region]) / max(
                    1e-12, np.linalg.norm(d[region])
                )
                if ratio < tol:
                    pr[~train] = predicted["local_scene"][~train]
            predicted["gated_" + str(round(100 * tol))] = pr
        for name, pr in predicted.items():
            for key, zone in [("core", CORE), ("ring", RING)]:
                row[name + "_" + key + "_gain"] = 1 - np.linalg.norm(
                    (d - pr)[zone]
                ) / np.linalg.norm(d[zone])
        rows.append(row)
    with (out / (filt + "_ablation.csv")).open("w", newline="") as h:
        writer = csv.DictWriter(h, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, nargs="+", required=True)
    ap.add_argument(
        "--positions",
        type=Path,
        default=None,
    )
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for filt in ("F212N", "F480M"):
        run(filt, args.data_dir, args.positions, args.output)
