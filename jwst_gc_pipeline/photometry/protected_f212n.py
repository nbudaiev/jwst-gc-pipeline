"""Opt-in protected bright-star fitting on individual F212N detector frames."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial import cKDTree
from scipy.special import eval_hermitenorm

from .epsf_hybrid import epsf_core_filename, read_epsf_core
from .psf_render import stamp_function

NATIVE_Y, NATIVE_X = np.mgrid[-14:15, -14:15]
NATIVE_R = np.hypot(NATIVE_X, NATIVE_Y)


def shape_basis(cx, cy):
    x = NATIVE_X - cx
    y = NATIVE_Y - cy
    a = np.exp(-0.5 * (x * x + y * y))
    taper = np.clip(4.5 - np.hypot(x, y), 0, 1)
    degrees = [
        (2, 0),
        (1, 1),
        (0, 2),
        (3, 0),
        (2, 1),
        (1, 2),
        (0, 3),
        (4, 0),
        (2, 2),
        (0, 4),
    ]
    b = np.stack(
        [
            eval_hermitenorm(i, x) * eval_hermitenorm(j, y) * a * taper
            for i, j in degrees
        ],
        -1,
    )
    b -= a[:, :, None] * b.sum(axis=(0, 1)) / a.sum()
    return b / np.max(abs(b), axis=(0, 1))


def fit_native(data, sigma, valid, spline, cut, floor):
    keep = valid & (NATIVE_R <= 8) & (NATIVE_R >= cut)
    ann = valid & (NATIVE_R >= 6) & (NATIVE_R <= 9)
    if keep.sum() < 60 or ann.sum() < 25:
        return None
    sigma = np.hypot(sigma, max(floor, 0.7 * np.median(sigma[ann])))
    x = y = 0.0
    weights = np.ones_like(data)
    sol = None
    for _ in range(6):
        xx = NATIVE_X - x
        yy = NATIVE_Y - y
        p = spline.ev(yy, xx)
        gx = spline.ev(yy, xx, dy=1)
        gy = spline.ev(yy, xx, dx=1)
        design = np.stack(
            [p, -gx, -gy, np.ones_like(xx), NATIVE_X / 8, NATIVE_Y / 8], -1
        )
        w = np.sqrt(weights[keep]) / sigma[keep]
        sol = np.linalg.lstsq(design[keep] * w[:, None], data[keep] * w, rcond=None)[0]
        if sol[0] <= 0:
            return None
        dx, dy = np.clip(sol[1:3] / sol[0], -0.4, 0.4)
        x, y = np.clip([x + dx, y + dy], -1.5, 1.5)
        d = (data - design @ sol) / sigma
        weights = np.minimum(1, 3 / np.maximum(abs(d), 1e-6))
        if max(abs(dx), abs(dy)) < 0.001:
            break
    star = render(spline, x, y, sol[0])
    bg = sol[3] + sol[4] * NATIVE_X / 8 + sol[5] * NATIVE_Y / 8
    peak = sol[0] * spline.ev(0, 0)
    b = shape_basis(x, y)
    use = keep & (NATIVE_R < 4.5)
    w = (
        np.minimum(1, 10 / np.maximum(abs((data - bg - star) / sigma), 1e-5))[use]
        ** 0.5
    )
    a = b[use] * peak * (w / sigma[use])[:, None]
    coeff = np.linalg.solve(
        a.T @ a + np.eye(b.shape[-1]) / 0.008**2,
        a.T @ ((data - bg - star)[use] * w / sigma[use]),
    )
    return {
        "x": x,
        "y": y,
        "flux": sol[0],
        "star": star,
        "peak": peak,
        "basis": b,
        "coeff": coeff,
    }


def render(spline, x, y, flux):
    m = flux * spline.ev(NATIVE_Y - y, NATIVE_X - x)
    return np.where(np.hypot(NATIVE_X - x, NATIVE_Y - y) < 11.5, m, 0.0)


def fit_protected(data, sigma, valid, spline, starting, neighbor_prior=0.065):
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
    # Conditional covariance of the flux and position fit, marginalizing the
    # sky plane and nuisance sources. The separate peer PSF is held fixed.
    cov = cho_solve(
        cho_factor(gram, check_finite=False), np.eye(len(beta), 3), check_finite=False
    )
    return {
        "relative_flux_error": np.sqrt(max(cov[0, 0], 0)) / beta[0],
        "x_error": np.sqrt(max(cov[1, 1], 0)) / beta[0],
        "y_error": np.sqrt(max(cov[2, 2], 0)) / beta[0],
        "x": cx,
        "y": cy,
        "flux": flux,
        "peak": flux * spline.ev(0, 0),
        "star": render(spline, cx, cy, flux),
    }


@lru_cache(maxsize=10)
def _empirical_grid(filename):
    return read_epsf_core(filename)


def _spline(grid, x, y):
    data = sum(weight * grid.data[k] for k, weight in grid.weights(x, y))
    axis = np.arange(data.shape[0]) / grid.oversampling - grid.radius
    return RectBivariateSpline(axis, axis, data)


def _features(x, y, fit):
    return [
        x / 600,
        y / 600,
        np.log(fit["peak"]) / 0.65,
        0.35 * np.sin(2 * np.pi * fit["x"]),
        0.35 * np.cos(2 * np.pi * fit["x"]),
        0.35 * np.sin(2 * np.pi * fit["y"]),
        0.35 * np.cos(2 * np.pi * fit["y"]),
    ]


class BrightWingGrouper:
    """Include seeds whose 5x5 fitting stamp intersects a bright primary's group.

    A residual peak can start beyond the normal grouping distance, then move
    inward up the unsubtracted primary wing during a single-source fit. Merge
    whole existing groups, nearest first, without exceeding the configured cap.
    """

    def __init__(self, grouper, science, mask, reference_xy=None):
        self.base = grouper
        self.min_separation = grouper.min_separation
        self.max_size = getattr(grouper, "max_size", 0)
        self.science = science
        self.mask = mask
        self.reference_xy = reference_xy

    def __call__(self, x, y):
        labels = np.asarray(self.base(x, y))
        xy = np.column_stack((x, y)).astype(float)
        if len(xy) < 2:
            return labels
        ix, iy = np.rint(xy).astype(int).T
        height, width = self.science.shape
        inside = np.flatnonzero(
            (ix >= 1) & (ix < width - 1) & (iy >= 1) & (iy < height - 1)
        )
        px, py = ix[inside], iy[inside]
        bright = inside[(self.science[py, px] >= 10500) & ~self.mask[py, px]]
        if not len(bright):
            return labels
        tree = cKDTree(xy)
        groups, ids, sizes = np.unique(labels, return_inverse=True, return_counts=True)
        parents = np.arange(len(groups))

        def root(i):
            while parents[i] != i:
                parents[i] = parents[parents[i]]
                i = parents[i]
            return i

        # The corner of a 5x5 stamp is sqrt(2)*2 pixels from its seed.
        radius = self.min_separation + np.hypot(2.0, 2.0)
        links = []
        for i in bright:
            px, py = ix[i], iy[i]
            if self.science[py, px] < 0.75 * np.nanmax(
                self.science[py - 1 : py + 2, px - 1 : px + 2]
            ):
                continue
            for j in tree.query_ball_point(xy[i], radius):
                if ids[i] != ids[j]:
                    links.append((np.linalg.norm(xy[i] - xy[j]), ids[i], ids[j]))
        if self.reference_xy is not None and len(self.reference_xy):
            # A retained reference detection sees the primary in its fit even
            # when it is outside the ordinary bright-wing grouping distance.
            distance, owners = cKDTree(xy[bright]).query(self.reference_xy)
            offsets, seeds = tree.query(self.reference_xy)
            for d, owner, offset, seed in zip(distance, owners, offsets, seeds):
                if d <= 12 and offset < 0.05:
                    links.append((d, ids[bright[owner]], ids[seed]))
        for _, a, b in sorted(links):
            a, b = root(a), root(b)
            if a != b and (self.max_size <= 0 or sizes[a] + sizes[b] <= self.max_size):
                parents[b] = a
                sizes[a] += sizes[b]
        leaders = np.array([root(i) for i in range(len(groups))])
        return groups[leaders[ids]]


def restore_reference_seeds(seeds, reference, primary_xy, min_sep):
    """Retain distinct, independently detected peaks in the corrected wings."""
    from astropy.table import vstack

    if not len(reference) or not len(primary_xy):
        return seeds
    ref = np.column_stack((reference["x_init"], reference["y_init"]))
    distance = cKDTree(primary_xy).query(ref)[0]
    # The corrected primary extends to r=10 and the finder kernel samples
    # neighbouring pixels. Restrict reference-only peaks to nominally resolved
    # separations (one FWHM, twice the ordinary half-FWHM seed dedup radius).
    keep = (distance >= 2 * min_sep) & (distance <= 12)
    if len(seeds):
        xy = np.column_stack((seeds["x_init"], seeds["y_init"]))
        keep &= cKDTree(xy).query(ref)[0] > min_sep
    if not np.any(keep):
        return seeds
    extra = reference[keep].copy()
    extra["protected_reference_seed"] = np.ones(len(extra), dtype=bool)
    current = seeds.copy()
    current["protected_reference_seed"] = np.zeros(len(current), dtype=bool)
    return vstack([current, extra], metadata_conflicts="silent")


def annulus_transfer_weight(residual, correction, error, mask):
    """Upper 95% bound on the correction fraction estimated outside the core."""
    good = ~mask & np.isfinite(residual + correction + error) & (error > 0)
    outer = good & (NATIVE_R > 6) & (NATIVE_R <= 9)
    ring = good & (NATIVE_R > 3) & (NATIVE_R <= 6)
    if outer.sum() < 25 or ring.sum() < 35:
        return 1.0
    b = residual[ring] - np.median(residual[outer])
    # Differences of the separately estimated before/after pedestals account
    # for small changes in the far PSF wing.
    d = (
        correction[ring]
        + np.median((residual - correction)[outer])
        - np.median(residual[outer])
    )
    w = 1 / error[ring] ** 2
    information = np.sum(w * d * d)
    if information <= 0:
        return 1.0
    amplitude = np.sum(w * d * b) / information
    error_scale = max(
        1.0, np.sqrt(np.sum(w * (b - np.clip(amplitude, 0, 1) * d) ** 2) / (len(d) - 1))
    )
    return float(np.clip(amplitude + 1.645 * error_scale / np.sqrt(information), 0, 1))


def refine(
    table,
    scene,
    science,
    error,
    mask,
    psf_model,
    grid_dir,
    detector,
    *,
    origin=(0, 0),
    psf_shape=(21, 21),
    update_catalog=True,
    annulus_transfer=False,
):
    """Replace catalogued bright primaries inside r=10 in the rendered scene.

    Modelled neighbours are removed before fitting. Uncatalogued companions
    enter the flux/centroid fit as nuisance templates, which are never subtracted.
    Shape coefficients use separate stars on this exposure. Use the original
    photometric system for the returned flux by matching encircled flux at r=8.
    A tapered transition retains production wings outside r=10.
    """
    grid = _empirical_grid(str(Path(grid_dir) / epsf_core_filename(detector, "F212N")))
    if update_catalog:
        table.meta.update(
            PTMODE="annulus" if annulus_transfer else "native",
            PTGRID=epsf_core_filename(detector, "F212N"),
            PTNREF=0,
            PTNFIT=0,
        )
    stamp = stamp_function(psf_model)
    height, width = science.shape
    half_y, half_x = np.asarray(psf_shape, int) // 2
    if min(half_y, half_x) < 10:
        raise ValueError("protected F212N fitting needs a stamp at least 21x21")
    xfit, yfit, fluxes = [
        np.asarray(table[k], dtype=float) for k in ("x_fit", "y_fit", "flux_fit")
    ]
    rows = np.where(
        np.isfinite(xfit + yfit + fluxes)
        & (fluxes > 0)
        & (xfit >= 15)
        & (xfit < width - 15)
        & (yfit >= 15)
        & (yfit < height - 15)
    )[0]
    if not len(rows):
        return 0
    xx, yy = np.rint(xfit[rows]).astype(int), np.rint(yfit[rows]).astype(int)
    # This first cut is cheap, and excludes faint satellites of bright stars
    # whose fit flux is too low to account for the central peak.
    rows = rows[(science[yy, xx] > 1900) & (fluxes[rows] > 1900)]
    calibrators, coefficients, bright = [], [], []
    for row in rows:
        x, y, flux = xfit[row], yfit[row], fluxes[row]
        ix, iy = round(x), round(y)
        region = np.s_[iy - 14 : iy + 15, ix - 14 : ix + 15]
        sig = np.asarray(error[region], float)
        valid = (
            ~mask[region] & np.isfinite(science[region]) & np.isfinite(sig) & (sig > 0)
        )
        if not np.all(valid[12:17, 12:17]):
            continue
        old = np.array(
            stamp(ix - 14, ix + 15, iy - 14, iy + 15, flux, x, y), dtype=float
        )
        old[(np.abs(NATIVE_X) > half_x) | (np.abs(NATIVE_Y) > half_y)] = 0
        if old[14, 14] < 1100:
            continue
        data = np.asarray(science[region] - scene[region], float) + old
        annulus = valid & (NATIVE_R >= 6) & (NATIVE_R <= 9)
        if annulus.sum() < 25:
            continue
        peak = data[14, 14] - np.median(data[annulus])
        if peak < 1900 or peak < 24 * sig[14, 14]:
            continue
        spline = _spline(grid, ix + origin[0], iy + origin[1])
        fit = fit_native(data, sig, valid, spline, 0, 2.0)
        if fit is None or np.hypot(ix + fit["x"] - x, iy + fit["y"] - y) > 1.0:
            continue
        calibrators.append(_features(ix, iy, fit))
        coefficients.append(fit["coeff"])
        if peak >= 10500:
            protected = fit_protected(data, sig, valid, spline, fit)
            if np.hypot(ix + protected["x"] - x, iy + protected["y"] - y) <= 1.0:
                bright.append((row, ix, iy, old, protected))
    if update_catalog:
        table.meta["PTNREF"] = len(calibrators)
    if len(calibrators) < 6 or not bright:
        return 0
    bank = np.asarray(calibrators)
    coeff = np.asarray(coefficients)
    applied = 0
    for row, ix, iy, old, fit in bright:
        loc = _features(ix, iy, fit)
        independent = np.flatnonzero(
            np.hypot((bank[:, 0] - loc[0]) * 600, (bank[:, 1] - loc[1]) * 600) > 14
        )
        if len(independent) < 5:
            continue
        dist = np.sum((bank[independent] - loc) ** 2, axis=1)
        near = independent[np.argsort(dist)[:30]]
        new = fit["star"] + fit["peak"] * (
            shape_basis(fit["x"], fit["y"]) @ np.median(coeff[near], axis=0)
        )
        x, y = ix + fit["x"], iy + fit["y"]
        radius = np.hypot(NATIVE_X - fit["x"], NATIVE_Y - fit["y"])
        taper = np.clip((10 - radius) / 2, 0, 1)
        nflux = (
            new[radius <= 8].sum()
            / stamp(ix - 14, ix + 15, iy - 14, iy + 15, 1.0, x, y)[radius <= 8].sum()
        )
        if not np.isfinite(nflux) or nflux <= 0:
            continue
        # A primary can move across its rounded stamp boundary. The correction
        # tapers to zero before the boundary so no neighboring wings are touched.
        region = np.s_[iy - 14 : iy + 15, ix - 14 : ix + 15]
        correction = taper * (new - old)
        weight = 1.0
        if annulus_transfer:
            weight = annulus_transfer_weight(
                science[region] - scene[region], correction, error[region], mask[region]
            )
            if weight == 0:
                continue
        scene[region] += weight * correction
        applied += 1
        if update_catalog:
            if "protected_f212n" not in table.colnames:
                table["protected_f212n"] = np.zeros(len(table), dtype=bool)
                table["protected_weight"] = np.full(len(table), np.nan)
                for k in (
                    "protected_flux_err",
                    "protected_x_err",
                    "protected_y_err",
                    "protected_core_rms",
                    "protected_qfit",
                    "protected_cfit",
                ):
                    table[k] = np.full(len(table), np.nan)
                for k in ("x_fit", "y_fit", "flux_fit"):
                    table[k + "_before_protected"] = table[k].copy()
            if weight < 1:
                original_flux = (1 - weight) * fluxes[row]
                new_flux = weight * nflux
                x = (xfit[row] * original_flux + x * new_flux) / (
                    original_flux + new_flux
                )
                y = (yfit[row] * original_flux + y * new_flux) / (
                    original_flux + new_flux
                )
                nflux = original_flux + new_flux
            table["x_fit"][row], table["y_fit"][row], table["flux_fit"][row] = (
                x,
                y,
                nflux,
            )
            table["protected_weight"][row] = weight
            table["protected_f212n"][row] = True
            table["protected_flux_err"][row] = nflux * fit.get(
                "relative_flux_error", np.nan
            )
            table["protected_x_err"][row] = fit.get("x_error", np.nan)
            table["protected_y_err"][row] = fit.get("y_error", np.nan)
    if update_catalog:
        table.meta["PTNFIT"] = applied
    if update_catalog and applied:
        for row in np.flatnonzero(table["protected_f212n"]):
            x, y = round(table["x_fit"][row]), round(table["y_fit"][row])
            area = np.s_[y - 2 : y + 3, x - 2 : x + 3]
            bg = table["local_bkg"][row] if "local_bkg" in table.colnames else 0.0
            residual = science[area] - scene[area] - bg
            good = ~mask[area] & np.isfinite(residual)
            flux = table["flux_fit"][row]
            table["protected_core_rms"][row] = np.sqrt(np.mean(residual[good] ** 2))
            table["protected_qfit"][row] = np.sum(abs(residual[good])) / flux
            table["protected_cfit"][row] = (
                residual[2, 2] / flux if good[2, 2] else np.nan
            )
    return applied
