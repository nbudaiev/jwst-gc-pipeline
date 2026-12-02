"""Disjoint-dither repeatability of residual maps, with a companion-throughput test.

Fit and center each exposure independently. Map each residual to a reference
detector grid at its fitted star center. Odd and even exposure mosaics have
disjoint science pixels. The population cross-prediction uses only calibration
stars. Withhold each test half, predicting its residual from the other half.
The repeat-map experiment is diagnostic because a companion also repeats.
"""

import argparse
import csv
import warnings
from pathlib import Path

import numpy as np
from dither_blends import shifted
from dither_population import INNER, RING, CoreGrid, R, X, Y
from scipy import ndimage

ZONE = R <= 6
FIT = R <= 4.5
TAPER = np.clip((4.5 - R) / 1.5, 0, 1)


def pairs(root, grids, filt):
    bank = []
    for obs in ("068", "118", "135"):
        h = np.load(root / f"{obs}_{filt}.npz")
        data, err, par, jac, train, stars = [
            h[k] for k in ("data", "err", "params", "jac", "train", "stars")
        ]
        for j in range(len(stars)):
            good = np.where(np.isfinite(par[:, j, 0]))[0]
            if len(good) < 3 or len(set(good % 2)) < 2:
                continue
            a = []
            ps = []
            for e in good:
                x, y, dx, dy, amp, _, _, _ = par[e, j]
                core = grids.spline(x, y).ev(Y - dy, X - dx) * amp
                norm = stars[j, 2]
                a.append(
                    shifted(
                        (data[e, j] - core) / norm,
                        [dx, dy],
                        np.zeros(2),
                        jac[e, j],
                        np.eye(2),
                    )
                )
                ps.append(
                    shifted(core / norm, [dx, dy], np.zeros(2), jac[e, j], np.eye(2))
                )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                aligned = np.stack(
                    [np.nanmean(np.asarray(a)[good % 2 == k], axis=0) for k in range(2)]
                )
                psf = np.nanmean(ps, axis=0)
            if not np.isfinite(aligned[:, ZONE]).all():
                continue
            noise = np.sqrt(np.mean(err[good, j][:, INNER] ** 2)) / stars[j, 2]
            bank.append(
                (
                    obs,
                    j,
                    stars[j, 0],
                    stars[j, 1],
                    norm,
                    train[j],
                    len(good),
                    noise,
                    aligned,
                    psf,
                )
            )
    return bank


def model(bank, filt, root):
    peak = np.array([b[4] for b in bank])
    train = np.array([b[5] for b in bank])
    images = np.array([b[8] for b in bank])
    rows = []
    examples = []
    for j in np.where(~train)[0]:
        obs, src, x, y, _, _, n, sigma, pair, psf = bank[j]
        refs = np.flatnonzero(train)
        # Cap selection by brightness. Include both directions to enforce symmetry.
        dist = np.abs(np.log(peak[refs] / peak[j]))
        refs = refs[np.argsort(dist)[:100]]
        ref = images[refs]
        mu = np.median(ref[:, :, ZONE], axis=(0, 1))
        centered = ref[:, :, ZONE] - mu
        scatter = np.maximum(0.0006, 1.4826 * np.median(abs(centered), axis=(0, 1)))
        clipped = np.clip(centered, -4 * scatter, 4 * scatter)
        xx = clipped.reshape(-1, ZONE.sum())
        yy = clipped[:, ::-1, :].reshape(xx.shape)
        # Symmetric positive-variance part of the cross covariance represents
        # structure that repeats in independent dither halves.
        cross = yy.T @ xx / len(xx)
        eig, ev = np.linalg.eigh((cross + cross.T) / 2)
        var = np.maximum(eig[-12:], 0)
        V = ev[:, -12:]
        signal = (V * var) @ V.T
        dif = (clipped[:, 0] - clipped[:, 1]) / np.sqrt(2)
        vnoise = np.maximum(
            (1.4826 * np.median(np.abs(dif), axis=0)) ** 2, (0.45 * sigma) ** 2
        )
        covariance = signal + np.diag(vnoise + 0.0008**2)
        mapping = np.linalg.solve(covariance, signal).T
        # Test a 3% companion as a fixed source in both halves; after refitting the
        # primary on unmodified exposures this is a differential residual-map test.
        rng = np.random.default_rng([10678, int(obs), int(x), int(y)])
        probes = []
        for radius in (2, 3, 5):
            t = rng.uniform(0, 2 * np.pi)
            dx, dy = radius * np.cos(t), radius * np.sin(t)
            inj = ndimage.shift(np.nan_to_num(psf), (dy, dx), order=3) * 0.03
            ap = np.hypot(X - dx, Y - dy) <= 2.5
            probes.append((radius, inj, ap))
        for k in range(2):
            a = pair[k]
            b = pair[1 - k]
            m = np.zeros_like(X)
            m[ZONE] = mu
            reg = np.zeros_like(X)
            reg[ZONE] = mu + mapping @ (a[ZONE] - mu)
            preds = {
                "fixed": np.zeros_like(X),
                "mean": m,
                "copy": a,
                "wiener": reg,
                "compact": reg * TAPER,
            }
            row = {
                "obs": obs,
                "filt": filt,
                "source": src,
                "x": x,
                "y": y,
                "peak": peak[j],
                "dithers": n,
                "half": k + 1,
                "sigma": sigma * peak[j],
            }
            for name, p in preds.items():
                for key, mask in [("core", INNER), ("ring", RING)]:
                    row[name + "_" + key] = (
                        np.sqrt(np.nanmean((b - p)[mask] ** 2)) * peak[j]
                    )
            for radius, inj, ap in probes:
                resp = np.zeros_like(X)
                resp[ZONE] = mapping @ inj[ZONE]
                for name, taper in [("wiener", 1), ("compact", TAPER)]:
                    row[f"{name}_t{radius}"] = np.sum(
                        ((inj - resp * taper) * inj)[ap]
                    ) / np.sum(inj[ap] ** 2)
            rows.append(row)
            examples.append([b, b - reg * TAPER, psf])
    with (root / f"{filt}_splits.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    np.savez_compressed(
        root / f"{filt}_splits.npz", stamps=np.array(examples, dtype=np.float32)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--grid", type=Path, required=True)
    p.add_argument("--filter", choices=["F212N", "F480M"], required=True)
    a = p.parse_args()
    model(pairs(a.out, CoreGrid(a.grid), a.filter), a.filter, a.out)
