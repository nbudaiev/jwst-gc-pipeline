"""Predict native F212N offsets of ordinary merged-catalog stars from other stars."""

from collections import Counter
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table
from scipy.spatial import cKDTree
from stdatamodels.jwst.datamodels import dqflags

from jwst_gc_pipeline.frame_wcs import frame_wcs

from .cross_dither_f212n import (
    BAD_DRIZZLE,
    STEP_ARCSEC,
    _psf,
    render_updates,
    select_sources,
)
from .psf_render import stamp_function


def _frame_rows(tree, world, wcs, ny, nx):
    cy, cx = (ny - 1) / 2, (nx - 1) / 2
    center = wcs.pixel_to_world(cx, cy)
    corners = wcs.pixel_to_world([0, 0, nx - 1, nx - 1], [0, ny - 1, 0, ny - 1])
    radius = np.max(center.separation(corners).rad) + np.deg2rad(2 / 3600)
    if np.isfinite(radius):
        subset = np.asarray(
            tree.query_ball_point(center.cartesian.xyz.value, 2 * np.sin(radius / 2)),
            dtype=int,
        )
    else:
        subset = np.arange(len(world))
    if not len(subset):
        return subset, np.empty((0, 2))
    xy = np.array(wcs.world_to_pixel(world[subset])).T
    valid = np.all(np.isfinite(xy), axis=1)
    return subset[valid], xy[valid]


def _ordinary(xy, local_tree, flux, ordinary, stamp, shape, pair, residual, dq):
    """Require the rendered core to equal its forward model from ordinary catalog rows."""
    x, y = xy
    ix, iy = round(x), round(y)
    section = np.s_[iy - 3 : iy + 4, ix - 3 : ix + 4]
    dy, dx = np.mgrid[-3:4, -3:4]
    flags = dq[section]
    core = dx**2 + dy**2 <= 9
    if np.any(flags[core] & dqflags.pixel["SATURATED"]):
        return False
    before = pair[0][section].astype(float) + pair[1][section] - residual[section]
    rect = ix - 3, ix + 4, iy - 3, iy + 4
    expected = np.zeros((7, 7))
    nearby = local_tree.query_ball_point(xy, np.hypot(*shape) / 2 + 5)
    for j in nearby:
        if ordinary[j]:
            expected += _psf(stamp, rect, *local_tree.data[j], flux[j], shape)
    core &= np.isfinite(before) & ((flags & BAD_DRIZZLE) == 0)
    return core.sum() >= 8 and np.max(abs(expected[core] - before[core])) <= 0.03


def _peer_differences(merged, ids, xy, primary_flux, frame_table, wcs, neighbors):
    native = np.column_stack((frame_table["x_fit"], frame_table["y_fit"]))
    good = np.all(np.isfinite(native), axis=1)
    native = native[good]
    fitted = frame_table[good]
    if not len(fitted):
        return None
    distance, index = cKDTree(native).query(xy)
    fitted = fitted[index]
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.asarray(fitted["flux_fit"]) / primary_flux
        snr = np.asarray(fitted["flux_fit"]) / np.asarray(fitted["flux_err"])
    measured = wcs.pixel_to_world(*native[index].T)
    east, north = merged["skycoord"][ids].spherical_offsets_to(measured)
    differences = np.column_stack(
        (100 * (ratio - 1), east.arcsec / STEP_ARCSEC, north.arcsec / STEP_ARCSEC)
    )
    criteria = (
        (distance < 1)
        & (neighbors.query(xy, k=2)[0][:, 1] > 3)
        & ~np.asarray(merged["replaced_saturated"])[ids]
        & (np.asarray(merged["nmatch_good"])[ids] >= 4)
        & (np.asarray(fitted["flags"]) == 0)
        & ~np.asarray(fitted["forced_refit"], bool)
        & (primary_flux > 1000)
        & (abs(differences[:, 0]) < 20)
        & (snr > 20)
        & np.all(np.isfinite(differences), axis=1)
    )
    return (
        (cKDTree(xy[criteria]), differences[criteria]) if criteria.sum() >= 8 else None
    )


def write_peer_products(
    catalog,
    science_path,
    output_wcs,
    frames,
    shape,
    directory,
    product_name,
    resample,
    save_model,
    include_model,
    native_bright,
    fitted_paths,
    raw_pairs,
    min_peak=10500.0,
):
    """Subtract a neighbor-predicted flux and centroid offset only on ordinary native cores."""
    targets = select_sources(
        catalog, science_path, min_peak, native_bright=native_bright
    )
    world = SkyCoord(catalog["skycoord"])
    finite = np.all(np.isfinite(world.cartesian.xyz.value), axis=0)
    sky_rows = np.flatnonzero(finite)
    tree = cKDTree(world[finite].cartesian.xyz.value.T)
    target_rows = {row for row, _, _, _ in targets}
    flux_column = "flux_fit" if "flux_fit" in catalog.colnames else "flux"
    if len(frames) != len(fitted_paths) or len(frames) != len(raw_pairs):
        raise ValueError(
            "Each detector render needs one native fit catalog and two raw products"
        )
    corrections, states = {}, Counter()
    for i, ((resid, _, grid), fitted, raw) in enumerate(
        zip(frames, fitted_paths, raw_pairs)
    ):
        if (
            Path(resid).name.replace("_mergedcat_residual.fits", "_residual.fits")
            != Path(raw[0]).name
        ):
            raise ValueError(f"Raw inputs and native render differ for {resid}")
        wcs = frame_wcs(resid, require_gwcs=True)
        stamp = stamp_function(grid)
        with ExitStack() as resources:
            images = [
                resources.enter_context(fits.open(p, memmap=True))["SCI"].data
                for p in [resid, *raw]
            ]
            native_resid, *raw_data = images
            flags = resources.enter_context(fits.open(resid, memmap=False))[
                "DQ"
            ].section
            ny, nx = native_resid.shape
            if any(im.shape != (ny, nx) for im in raw_data):
                raise ValueError(f"Different raw and retained render shapes in {resid}")
            ids, xy = _frame_rows(tree, world[finite], wcs, ny, nx)
            ids = sky_rows[ids]
            if not len(ids):
                continue
            relevant = np.flatnonzero(np.isin(ids, list(target_rows)))
            if not len(relevant):
                continue
            local_tree = cKDTree(xy)
            flux = np.asarray(catalog[flux_column])[ids]
            calibration = _peer_differences(
                catalog, ids, xy, flux, Table.read(fitted), wcs, local_tree
            )
            if calibration is None:
                states["no_calibrators"] += len(relevant)
                continue
            peer_tree, values = calibration
            ordinary = (
                ~np.asarray(catalog["replaced_saturated"])[ids]
                & np.isfinite(flux)
                & (flux > 0)
            )
            updates = []
            for j in relevant:
                x, y = xy[j]
                if min(x, y, nx - 1 - x, ny - 1 - y) < 10:
                    states["detector_edge"] += 1
                    continue
                if not _ordinary(
                    xy[j],
                    local_tree,
                    flux,
                    ordinary,
                    stamp,
                    shape,
                    raw_data,
                    native_resid,
                    flags,
                ):
                    states["other_render"] += 1
                    continue
                # Include at most the 40 nearest calibrators outside a 10-pixel
                # exclusion disk. The target and its immediate neighbors cannot vote.
                d, idx = peer_tree.query(
                    xy[j],
                    k=min(
                        40
                        + int(
                            peer_tree.query_ball_point(xy[j], 10, return_length=True)
                        ),
                        len(values),
                    ),
                )
                selected = idx[d >= 10][:40]
                if len(selected) < 8:
                    states["no_calibrators"] += 1
                    continue
                theta = np.clip(0.25 * np.median(values[selected], axis=0), -5.0, 5.0)
                if np.any(theta):
                    updates.append((int(ids[j]), (x, y), flux[j], theta))
                    states["adjusted"] += 1
            corrections[i] = updates
    metadata = {
        "method": "quarter of the median offset of other stars in this detector exposure",
        "science_peak_min_mjysr": float(min_peak),
        "minimum_peer_count": 8,
        "maximum_peer_count": 40,
        "minimum_peer_distance_px": 10.0,
        "ordinary_core_tolerance_mjysr": 0.03,
        "route_counts": dict(states),
    }
    return render_updates(
        catalog,
        output_wcs,
        frames,
        shape,
        directory,
        product_name,
        resample,
        save_model,
        include_model,
        corrections,
        "peer",
        metadata,
    )
