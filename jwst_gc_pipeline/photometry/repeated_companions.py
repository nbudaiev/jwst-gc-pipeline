"""Find close DAO sources independently resolved with their primary across dither exposures."""

from collections import defaultdict

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from scipy.spatial import cKDTree


def repeated_companion_seeds(base, tables, fwhm, match_radius):
    """Return new seeds supported by at least three co-measured pairs with consistent offsets and flux ratios."""
    base_xyz = base.icrs.cartesian.xyz.value.T
    tree = cKDTree(base_xyz)
    width = fwhm.to_value(u.rad)
    maximum = match_radius.to_value(u.rad)
    votes = defaultdict(list)
    required = {
        "group_id",
        "group_size",
        "flags",
        "forced_refit",
        "qfit",
        "cfit",
        "flux_fit",
        "flux_err",
        "skycoord_centroid",
    }
    for table in tables:
        if not required.issubset(table.colnames):
            continue
        flux = np.asarray(table["flux_fit"], dtype=float)
        error = np.asarray(table["flux_err"], dtype=float)
        group_id = np.asarray(table["group_id"], dtype=float)
        qfit = np.asarray(table["qfit"], dtype=float)
        use = (
            (np.asarray(table["group_size"]) >= 2)
            & np.isfinite(group_id)
            & (np.asarray(table["flags"]) == 0)
            & ~np.asarray(table["forced_refit"], bool)
            & (error > 0)
            & (flux > 10 * error)
            & (qfit >= 0)
            & (qfit < 0.4)
            & (np.abs(table["cfit"]) < 0.4)
        )
        rows = np.flatnonzero(use)
        if len(rows) < 2:
            continue
        xyz = table["skycoord_centroid"][rows].icrs.cartesian.xyz.value.T
        valid = np.all(np.isfinite(xyz), axis=1)
        rows, xyz = rows[valid], xyz[valid]
        distance, owner = tree.query(xyz)
        groups = defaultdict(list)
        for i in np.flatnonzero(distance < maximum):
            groups[int(owner[i]), int(group_id[rows[i]])].append(i)
        visit = table.meta.get("VISIT", table.meta.get("visit"))
        exp = table.meta.get("EXPOSURE", table.meta.get("exposure"))
        if exp is None or visit is None:
            continue
        epoch = (str(visit), str(table.meta.get("VGROUP", "")), str(exp))
        for (primary, _), members in groups.items():
            if len(members) < 2:
                continue
            anchor = min(members, key=lambda i: distance[i])
            if distance[anchor] > 0.35 * width:
                continue
            for i in members:
                vector = xyz[i] - xyz[anchor]
                if (
                    0.65 * width <= np.linalg.norm(vector) <= maximum
                    and distance[i] >= 0.5 * width
                ):
                    votes[primary].append(
                        (epoch, xyz[i], vector, flux[rows[i]] / flux[rows[anchor]])
                    )
    result = []
    tolerance = 0.15 * width
    for records in votes.values():
        if len({r[0] for r in records}) < 3:
            continue
        positions = np.asarray([r[1] for r in records])
        vectors = np.asarray([r[2] for r in records])
        ratios = np.asarray([r[3] for r in records])
        proposals = []
        for i, (_, position, vector, ratio) in enumerate(records):
            # A repeated pair must recur in absolute sky position, within-frame
            # separation/angle, and contrast. Each readout can vote only once.
            close = (
                (np.linalg.norm(positions - position, axis=1) <= tolerance)
                & (np.linalg.norm(vectors - vector, axis=1) <= tolerance)
                & (np.abs(np.log(ratios / ratio)) <= np.log(1.35))
            )
            by_epoch = {}
            indices = np.flatnonzero(close)
            distance = np.linalg.norm(positions[indices] - position, axis=1)
            for j in indices[np.argsort(distance, kind="stable")]:
                by_epoch.setdefault(records[j][0], j)
            if len(by_epoch) >= 3:
                indices = list(by_epoch.values())
                center = np.median(positions[indices], axis=0)
                center /= np.linalg.norm(center)
                scatter = np.median(np.linalg.norm(positions[indices] - center, axis=1))
                proposals.append((-len(indices), scatter, i, center))
        accepted = []
        for _, _, _, center in sorted(proposals, key=lambda x: x[:3]):
            if all(np.linalg.norm(center - p) >= 0.65 * width for p in accepted):
                accepted.append(center)
        result.extend(accepted)
    if not result:
        return SkyCoord([], [], unit="deg")
    sky = SkyCoord(np.asarray(result), representation_type="cartesian", frame="icrs")
    return SkyCoord(sky.spherical.lon, sky.spherical.lat, frame="icrs")
