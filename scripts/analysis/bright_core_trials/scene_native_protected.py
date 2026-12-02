"""Marginalize over potential neighboring point sources in native flux/centroid fits."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve


def fit(data, sigma, valid, spline, starting, neighbor_prior=0.065):
    from scene_native import NATIVE_R, NATIVE_X, NATIVE_Y, render

    use = valid & (NATIVE_R <= 7)
    x = NATIVE_X[use]
    y = NATIVE_Y[use]
    cx = starting["x"]
    cy = starting["y"]
    initial = starting["flux"]
    # Stellar PSF kernel columns remain signed. Their amplitudes receive a
    # zero-centered prior; the final subtraction includes only the primary.
    rad = np.repeat([2.05, 3.5, 5.0], 8)
    angle = np.tile(np.arange(8) * np.pi / 4, 3)
    dx = rad * np.cos(angle)
    dy = rad * np.sin(angle)
    floor = max(0.05, 0.7 * np.median(sigma[valid & (NATIVE_R >= 6) & (NATIVE_R <= 9)]))
    sig = np.hypot(sigma[use], floor)
    values = data[use] / initial
    sig = sig / initial
    robust = np.ones_like(values)
    for _ in range(3):
        xx = x - cx
        yy = y - cy
        p = spline.ev(yy, xx)
        gx = spline.ev(yy, xx, dy=1)
        gy = spline.ev(yy, xx, dx=1)
        noise = spline.ev(yy[:, None] - dy, xx[:, None] - dx)
        a = np.column_stack((p, -gx, -gy, np.ones(len(x)), x / 8, y / 8, noise))
        wt = np.sqrt(robust) / sig
        mat = a * wt[:, None]
        gram = mat.T @ mat
        reg = np.r_[
            1.0, 1.0, 1.0, 1e-8, 1e-8, 1e-8, np.full(len(dx), 8 / neighbor_prior**2)
        ]
        np.fill_diagonal(gram, gram.diagonal() + reg)
        beta = cho_solve(
            cho_factor(gram, check_finite=False),
            mat.T @ (wt * values) + np.r_[1.0, np.zeros(a.shape[1] - 1)],
            check_finite=False,
        )
        if beta[0] <= 0:
            return starting
        step = np.clip(beta[1:3] / beta[0], -0.3, 0.3)
        cx, cy = np.clip([cx + step[0], cy + step[1]], -1.5, 1.5)
        robust = np.minimum(1, 3 / np.maximum(np.abs(values - a @ beta) / sig, 1e-8))
    flux = beta[0] * initial
    return {
        "x": cx,
        "y": cy,
        "flux": flux,
        "peak": flux * spline.ev(0, 0),
        "star": render(spline, cx, cy, flux),
    }
