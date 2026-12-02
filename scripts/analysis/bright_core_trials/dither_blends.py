"""Use other dithers to predict repeatable structure and test a two-star scene.

The image-transfer diagnostic can copy sky features. The explicit two-source
fit separately returns the primary-subtracted image and the full scene residual.
Neighbor position and amplitude are inferred from other exposures only.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from dither_population import INNER, PLANE, RING, CoreGrid, R, X, Y, template
from scipy import ndimage


def projected_templates(grid, x, y, dx, dy, jac, offsets, weight):
    s = grid.spline(x, y)
    p, px, py = template(s, dx, dy)
    # Remove primary flux/position and background degeneracy from companion templates.
    design = np.stack([p, px, py, *PLANE.transpose(2, 0, 1)], axis=-1)
    g = weight > 0
    a = design[g] * weight[g, None]
    xy = offsets @ jac.T
    v = Y[None] - dy - xy[:, 1, None, None]
    u = X[None] - dx - xy[:, 0, None, None]
    basis = s.ev(v, u)
    target = basis[:, g] * weight[g]
    coeff = np.linalg.lstsq(a, target.T, rcond=None)[0]
    perp = target - coeff.T @ a.T
    return basis, design, coeff, perp


def shifted(a, phase_from, phase_to, jac_from, jac_to):
    # Rounding the catalogue reference to each frame's pixel center changes phase.
    xy = np.stack([X - phase_to[0], Y - phase_to[1]]).reshape(2, -1)
    q = (jac_from @ np.linalg.solve(jac_to, xy)) + np.asarray(phase_from)[:, None] + 8
    f = np.isfinite(a)
    z = ndimage.map_coordinates(
        np.nan_to_num(a), q[::-1], order=3, mode="constant", cval=0
    )
    support = ndimage.map_coordinates(
        f.astype(float), q[::-1], order=1, mode="constant", cval=0
    )
    return np.where(support > 0.99, z, np.nan).reshape(R.shape)


def run(args):
    filt = "F212N" if args.det == "nrcb2" else "F480M"
    key = f"{args.obs}_{filt}"
    cache = np.load(args.out / f"{key}.npz")
    pred = np.load(args.out / f"{key}_pred.npz")
    stars, train, data, err, par, jac = [
        cache[k] for k in ("stars", "train", "data", "err", "params", "jac")
    ]
    dp, flux, valid, base = [pred[k] for k in ("dp", "flux", "valid", "base")]
    grid = CoreGrid(args.grid)
    radii = [1.5, 2.25, 3, 3.75, 4.5, 5.25, 6.0]
    offsets = np.concatenate(
        [
            r
            * np.array(
                [
                    (np.cos(t), np.sin(t))
                    for t in np.arange(0, 2 * np.pi, 2 * np.pi / round(6 * r))
                ]
            )
            for r in radii
        ]
    )
    rows = []
    stamps = []
    for j in np.where(~train & (valid.sum(axis=0) >= 3))[0]:
        es = np.where(valid[:, j])[0]
        train_res = {}
        nums = {}
        dens = {}
        held = {}
        for e in es:
            x, y, dx, dy, amp, _rx, _ry, noise = par[e, j]
            s = grid.spline(x, y)
            p = s.ev(Y - dy, X - dx)
            train_res[e] = data[e, j] / amp - p
            weight = np.where(
                (R <= 7) & np.isfinite(err[e, j] + data[e, j]),
                amp / np.hypot(err[e, j], noise),
                0,
            )
            _, _, _, perp = projected_templates(
                grid, x, y, dx, dy, jac[e, j], offsets, weight
            )
            g = weight > 0
            nums[e] = perp @ (train_res[e][g] * weight[g])
            dens[e] = np.sum(perp**2, axis=1)
            phase = np.array([dx, dy]) + jac[e, j] @ dp[e, j, :2]
            basis, design, c, _ = projected_templates(
                grid, x, y, *phase, jac[e, j], offsets, weight
            )
            held[e] = (basis, design, c, phase)
        for e in es:
            others = es[es != e]
            numerator = np.sum([nums[i] for i in others], axis=0)
            denominator = np.sum([dens[i] for i in others], axis=0)
            ratio = np.clip(numerator / denominator, 0, 0.35)
            merit = 2 * numerator * ratio - denominator * ratio**2
            k = np.argmax(merit)
            # Require positive evidence in every training exposure used for this decision.
            accepted = (
                merit[k] > 36 and np.mean([nums[i][k] > 0 for i in others]) >= 0.75
            )
            rel = ratio[k] if accepted else 0.0
            basis, design, c, phase = held[e]
            primary_delta = -(design[:, :, :3] @ c[:3, k]) * rel * flux[e, j]
            r0 = data[e, j] - base[e, j]
            r_primary = r0 - primary_delta
            scene = r_primary - flux[e, j] * rel * basis[k]
            peers = np.stack(
                [
                    shifted(train_res[i], par[i, j, 2:4], phase, jac[i, j], jac[e, j])
                    for i in others
                ]
            )
            sky_transfer = r0 - np.nanmedian(peers, axis=0) * flux[e, j]
            row = {
                "obs": args.obs,
                "filt": filt,
                "source": j,
                "exposure": e + 1,
                "peak": stars[j, 2],
                "n": len(es),
                "sky": par[e, j, 7],
                "err_core": np.sqrt(np.mean(err[e, j][INNER] ** 2)),
                "neighbor_flux": rel,
                "neighbor_sigma": np.sqrt(merit[k]),
                "dx": offsets[k, 0],
                "dy": offsets[k, 1],
            }
            for label, im in [
                ("base", r0),
                ("primary", r_primary),
                ("scene", scene),
                ("repeat", sky_transfer),
            ]:
                for zone, mask in [("core", INNER), ("ring", RING)]:
                    row[label + "_" + zone] = np.sqrt(np.nanmean(im[mask] ** 2))
            rows.append(row)
            stamps.append([r0, r_primary, scene, sky_transfer])
    with (args.out / f"{key}_blends.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    np.savez_compressed(
        args.out / f"{key}_blends.npz", resid=np.asarray(stamps).astype("f4")
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--grid", type=Path, required=True)
    p.add_argument("--obs", required=True)
    p.add_argument("--det", choices=["nrcb2", "nrcblong"], required=True)
    run(p.parse_args())
