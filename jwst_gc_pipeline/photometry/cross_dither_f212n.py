"""Experimental terminal F212N flux and centroid refinement on independent dithers.

The reference is the final merged catalog. Only isolated, unsaturated primaries
are eligible. Signed nearby PSFs protect companion flux while estimating a
common offset. Each detector image uses a correction learned without its own
exposure. The originating catalogs and mosaic remain available for comparison.
"""

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import asdf
import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS
from drizzle.resample import Drizzle
from scipy.ndimage import shift
from scipy.optimize import lsq_linear
from scipy.spatial import cKDTree
from stdatamodels.jwst.datamodels import dqflags

from jwst_gc_pipeline.frame_wcs import frame_wcs

from .psf_render import stamp_function

Y, X = np.mgrid[-10:11, -10:11]
R = np.hypot(X, Y)
SKY = (R > 6) & (R <= 9)
FIT = R <= 5
STEP_ARCSEC = 0.00093
BAD_DRIZZLE = dqflags.pixel["DO_NOT_USE"] | dqflags.pixel["NON_SCIENCE"]


def _center(image):
    if np.sum(SKY & np.isfinite(image)) < 25:
        return np.full(image.shape, np.nan)
    return image - np.nanmedian(image[SKY])


def fit_shared_offset(residual, derivatives):
    """Return offsets in percent flux and 0.00093 arcsec east and north."""
    r = _center(residual)
    j = np.array([_center(im) for im in derivatives])
    ok = FIT & np.isfinite(r) & np.all(np.isfinite(j), axis=0)
    if np.count_nonzero(ok) < 0.8 * np.count_nonzero(FIT):
        return np.zeros(3)
    design = j[:, ok].T
    if np.any(np.linalg.norm(design, axis=0) < 1) or np.linalg.cond(design) > 100:
        return np.zeros(3)
    noise = max(1.0, 1.4826 * np.nanmedian(abs(r[SKY])))
    unit = np.nan_to_num(j[0])
    nuisance = []
    for radius in (2.0, 3.0):
        for theta in np.arange(8) * np.pi / 4:
            offset = (radius * np.sin(theta), radius * np.cos(theta))
            nuisance.append(shift(unit, offset, order=3, mode="constant")[ok])
    design = np.column_stack((design, np.asarray(nuisance).T))
    prior = np.r_[np.full(3, noise / 2), np.full(len(nuisance), 0.15 * noise)]
    design = np.vstack((design, np.diag(prior)))
    lo = np.r_[np.full(3, -5.0), np.full(len(nuisance), -np.inf)]
    hi = -lo
    fit = lsq_linear(design, np.r_[-r[ok], np.zeros(len(prior))], bounds=(lo, hi))
    if not fit.success:
        return np.zeros(3)
    theta = fit.x[:3].copy()
    theta[0] /= 3.0
    norm2 = theta[1:] @ theta[1:]
    theta[1:] *= norm2 / (norm2 + (0.02 / 0.03) ** 2)
    return theta


def _stack(images, weights):
    images = np.asarray(images, dtype=float)
    weights = np.asarray(weights, dtype=float)
    valid = np.isfinite(images) & np.isfinite(weights) & (weights > 0)
    w = np.where(valid, weights, 0)
    total = np.sum(w, axis=0)
    return np.divide(
        np.sum(np.where(valid, images, 0) * w, axis=0),
        total,
        out=np.full(total.shape, np.nan),
        where=total > 0,
    )


def select_sources(catalog, science_path, min_peak=10500.0, native_bright=None):
    """Select catalog-backed science peaks and screen mutually blended primaries."""
    sky = SkyCoord(catalog["skycoord"])
    flux_col = "flux_fit" if "flux_fit" in catalog.colnames else "flux"
    flux = np.asarray(catalog[flux_col], dtype=float)
    finite = np.isfinite(sky.ra.deg + sky.dec.deg + flux) & (flux > 0)
    rows = np.flatnonzero(finite)
    if not len(rows):
        return []
    extra = set()
    if native_bright is not None and len(native_bright):
        index, separation, _ = native_bright.match_to_catalog_sky(sky[rows])
        extra = set(rows[np.asarray(index)[separation.to_value(u.mas) < 45]])
    with fits.open(science_path) as h:
        image = h["SCI"].data
        w = WCS(h["SCI"].header).celestial
        x, y = w.world_to_pixel(sky[rows])
        good = np.isfinite(x + y)
        xy = np.column_stack((x[good], y[good]))
        rows = rows[good]
        if not len(rows):
            return []
        isolation = (
            cKDTree(xy).query(xy, k=2)[0][:, 1]
            if len(rows) > 1
            else np.full(len(rows), np.inf)
        )
        found = []
        for row, (sx, sy), sep in zip(rows, xy, isolation):
            if (
                "replaced_saturated" in catalog.colnames
                and catalog["replaced_saturated"][row]
            ):
                continue
            ix, iy = round(sx), round(sy)
            if (
                min(ix, iy, image.shape[1] - ix - 1, image.shape[0] - iy - 1) < 12
                or sep < 0.08 / 0.031
            ):
                continue
            local = image[iy - 1 : iy + 2, ix - 1 : ix + 2]
            if not np.isfinite(local).any() or (
                row not in extra and np.nanmax(local) < min_peak
            ):
                continue
            dy, dx = np.unravel_index(np.nanargmax(local), local.shape)
            mx, my = ix + dx - 1, iy + dy - 1
            if row not in extra and image[my, mx] < np.nanmax(
                image[my - 4 : my + 5, mx - 4 : mx + 5]
            ):
                continue
            found.append((int(row), int(mx), int(my), float(flux[row])))
    if len(found) < 2:
        return found
    xy = np.array([(t[1], t[2]) for t in found])
    distant = cKDTree(xy).query(xy, k=2)[0][:, 1] >= 18
    return [t for t, keep in zip(found, distant) if keep]


def _psf(stamp, rect, x, y, flux, shape):
    x0, x1, y0, y1 = rect
    xx, yy = round(x), round(y)
    lo, hi = max(x0, xx - shape[1] // 2), min(x1, xx - shape[1] // 2 + shape[1])
    bot, top = max(y0, yy - shape[0] // 2), min(y1, yy - shape[0] // 2 + shape[0])
    result = np.zeros((y1 - y0, x1 - x0), dtype="f4")
    if hi > lo and top > bot:
        result[bot - y0 : top - y0, lo - x0 : hi - x0] = stamp(
            lo, hi, bot, top, flux, x, y
        )
    return result


def _drizzle(image, weight, mapping):
    dr = Drizzle(out_shape=(21, 21), disable_ctx=True, fillval="nan")
    dr.add_image(
        np.nan_to_num(image),
        exptime=1.0,
        pixmap=mapping,
        weight_map=weight,
        pixfrac=1.0,
    )
    return dr.out_img, dr.out_wht


@dataclass
class Measurement:
    frame: int
    dither: tuple
    position: tuple
    flux: float
    layers: np.ndarray
    weight: np.ndarray


def _observations(targets, catalog, frames, output_wcs, shape):
    source_rows = [t[0] for t in targets]
    coords = SkyCoord(catalog["skycoord"][source_rows])
    east = coords.directional_offset_by(90 * u.deg, STEP_ARCSEC * u.arcsec)
    north = coords.directional_offset_by(0 * u.deg, STEP_ARCSEC * u.arcsec)
    results = defaultdict(list)
    for fi, (residual_path, _, grid) in enumerate(frames):
        w = frame_wcs(residual_path, require_gwcs=True)
        xy = np.array(w.world_to_pixel(coords)).T
        xp = np.array(w.world_to_pixel(east)).T
        yp = np.array(w.world_to_pixel(north)).T
        stamp = stamp_function(grid)
        with fits.open(residual_path, memmap=False) as h:
            hd = h[0].header
            dither = tuple(
                str(hd.get(k, ""))
                for k in (
                    "PROGRAM",
                    "OBSERVTN",
                    "VISIT",
                    "VISITGRP",
                    "SEQ_ID",
                    "ACT_ID",
                    "EXPOSURE",
                )
            )
            if not hd.get("EXPOSURE"):
                raise ValueError(f"Missing exposure identifier in {residual_path}")
            sci = h["SCI"].data
            # DQ is an unsigned FITS scaled array. Read small sections to avoid
            # loading a whole detector for every batch of source positions.
            dq = h["DQ"]
            for j, (row, mx, my, flux) in enumerate(targets):
                x, y = xy[j]
                if (
                    not np.isfinite(x + y)
                    or min(x, y, sci.shape[1] - x - 1, sci.shape[0] - y - 1) < 1
                ):
                    continue
                ix, iy = round(x), round(y)
                rect = (
                    max(0, ix - 16),
                    min(sci.shape[1], ix + 17),
                    max(0, iy - 16),
                    min(sci.shape[0], iy + 17),
                )
                x0, x1, y0, y1 = rect
                window = np.s_[y0:y1, x0:x1]
                image = sci[window]
                flags = dq.section[window]
                gy, gx = np.mgrid[y0:y1, x0:x1]
                pixsky = w.pixel_to_world(gx, gy)
                ux, uy = output_wcs.invert(
                    pixsky.ra.deg, pixsky.dec.deg, with_bounding_box=False
                )
                mapping = np.stack((ux - mx + 10, uy - my + 10), axis=-1)
                weight = (
                    np.isfinite(image)
                    & ((flags & (BAD_DRIZZLE | dqflags.pixel["SATURATED"])) == 0)
                ).astype("f4")
                old = _psf(stamp, rect, x, y, flux, shape)
                layers = [
                    image,
                    -0.01 * old,
                    old - _psf(stamp, rect, *xp[j], flux, shape),
                    old - _psf(stamp, rect, *yp[j], flux, shape),
                ]
                projected = [_drizzle(a, weight, mapping) for a in layers]
                stack = np.array([p[0] for p in projected])
                weight = projected[0][1] * float(hd["EFFEXPTM"])
                results[row].append(
                    Measurement(fi, dither, (x, y), flux, stack, weight)
                )
    return results


def _training_weights(visits, robust):
    weights = np.asarray([visit.weight for visit in visits])
    if not robust:
        return weights
    core = R <= 3
    rms = []
    for visit in visits:
        values = _center(visit.layers[0])[core]
        values = values[np.isfinite(values)]
        rms.append(
            np.sqrt(np.mean(values**2)) if len(values) >= 0.8 * core.sum() else np.nan
        )
    rms = np.asarray(rms)
    finite = np.isfinite(rms)
    if not finite.any():
        return weights
    typical = max(1.0, np.median(rms[finite]))
    factor = np.ones(len(rms))
    outlier = finite & (rms > 2.5 * typical)
    factor[outlier] = (typical / rms[outlier]) ** 2
    return weights * factor[:, None, None]


def _corrections(
    targets, catalog, frames, output_wcs, shape, flux_multiplier, robust_dithers
):
    corrections = defaultdict(list)
    for start in range(0, len(targets), 128):
        records = _observations(
            targets[start : start + 128], catalog, frames, output_wcs, shape
        )
        for row, visits in records.items():
            if len({v.dither for v in visits}) < 4:
                continue
            for v in visits:
                other = [o for o in visits if o.dither != v.dither]
                # A sky location seen by two chips in one dither remains a
                # single held-out exposure. The weights handle chip-edge overlap.
                weights = _training_weights(other, robust_dithers)
                projected = [
                    _stack([o.layers[k] for o in other], weights) for k in range(4)
                ]
                theta = fit_shared_offset(projected[0], projected[1:])
                theta[0] *= flux_multiplier
                if np.any(theta):
                    corrections[v.frame].append((row, v.position, v.flux, theta))
    return corrections


def write_cross_dither_products(
    catalog,
    science_path,
    output_wcs,
    frames,
    shape,
    pipeline_dir,
    product_name,
    resample,
    save_model,
    include_model=True,
    min_peak=10500.0,
    native_bright=None,
    flux_multiplier=1.0,
    robust_dithers=False,
):
    """Create separately named residual/model mosaics from final native M7 renders.

    Each frame tuple contains its already rendered residual path, model path and
    detector-specific PSF grid in that image's coordinate system.
    """
    if not 0.0 <= flux_multiplier <= 1.0:
        raise ValueError(
            "The cross-dither flux multiplier must be between zero and one"
        )
    targets = select_sources(
        catalog, science_path, min_peak, native_bright=native_bright
    )
    with asdf.open(output_wcs) as a:
        corrections = (
            _corrections(
                targets,
                catalog,
                frames,
                a["wcs"],
                shape,
                flux_multiplier,
                robust_dithers,
            )
            if targets
            else {}
        )
    metadata = {
        "method": "leave-one-exposure-out regularized flux and celestial centroid",
        "science_peak_min_mjysr": float(min_peak),
        "native_protected_rows_included": native_bright is not None,
        "minimum_distinct_exposures": 4,
        "flux_scale": flux_multiplier / 3.0,
        "robust_dither_weights": bool(robust_dithers),
        "centroid_damping_detector_px": 0.02,
        "signed_nuisance_radii_output_px": [2.0, 3.0],
    }
    return render_updates(
        catalog,
        output_wcs,
        frames,
        shape,
        pipeline_dir,
        product_name,
        resample,
        save_model,
        include_model,
        corrections,
        "crossdither",
        metadata,
    )


def render_updates(
    catalog,
    output_wcs,
    frames,
    shape,
    pipeline_dir,
    product_name,
    resample,
    save_model,
    include_model,
    corrections,
    token,
    metadata,
):
    """Render the specified detector PSF shifts and keep ordinary products intact."""
    rows = []
    residuals = []
    models = []
    with TemporaryDirectory(dir=pipeline_dir, prefix=".cross_dither_") as scratch:
        for fi, (rp, mp, grid) in enumerate(frames):
            edits = corrections.get(fi, [])
            if not edits:
                residuals.append(rp)
                if include_model:
                    models.append(mp)
                continue
            w = frame_wcs(rp, require_gwcs=True)
            stamp = stamp_function(grid)
            image_shape = fits.getheader(rp, "SCI")
            ny_image, nx_image = image_shape["NAXIS2"], image_shape["NAXIS1"]
            pending = []
            for row, (x, y), flux, theta in edits:
                sc = catalog["skycoord"][row].spherical_offsets_by(
                    theta[1] * STEP_ARCSEC * u.arcsec, theta[2] * STEP_ARCSEC * u.arcsec
                )
                nx, ny = map(float, w.world_to_pixel(sc))
                # Bound both the original and the relocated finite PSF stamps.
                margin = max(shape) // 2 + 2
                rect = (
                    max(0, round(x) - margin),
                    min(nx_image, round(x) + margin + 1),
                    max(0, round(y) - margin),
                    min(ny_image, round(y) + margin + 1),
                )
                old = _psf(stamp, rect, x, y, flux, shape)
                new = _psf(stamp, rect, nx, ny, flux * (1 + theta[0] / 100), shape)
                x0, x1, y0, y1 = rect
                pending.append((np.s_[y0:y1, x0:x1], old - new))
                rows.append(
                    (
                        Path(rp).name,
                        row,
                        theta[0],
                        theta[1] * STEP_ARCSEC * 1000,
                        theta[2] * STEP_ARCSEC * 1000,
                    )
                )
            for source, sign, names in (
                [(rp, 1, residuals), (mp, -1, models)]
                if include_model
                else [(rp, 1, residuals)]
            ):
                with fits.open(source) as h:
                    array = h["SCI"].data.copy()
                for window, delta in pending:
                    array[window] += sign * delta
                path = str(Path(scratch) / Path(source).name)
                save_model(source, path, array)
                names.append(path)
        for name, paths in [("residual", residuals), ("model", models)]:
            if paths:
                stem = product_name.replace(
                    "mergedcat_residual", f"mergedcat_{token}_{name}"
                )
                resample(
                    paths, pipeline_dir, stem, crop_to_data=False, output_wcs=output_wcs
                )
    audit = Table(
        rows=rows,
        names=["frame", "catalog_row", "delta_flux_percent", "east_mas", "north_mas"],
        dtype=["U255", int, float, float, float],
    )
    audit.meta.update(metadata)
    audit.write(
        Path(pipeline_dir) / (product_name + f"_{token}_offsets.ecsv"),
        overwrite=True,
    )
    return len(audit)
