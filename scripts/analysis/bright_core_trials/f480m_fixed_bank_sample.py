"""Compare a fixed external F480M reference bank on a brightness-stratified science sample."""

from contextlib import ExitStack

import numpy as np
from astropy.io import fits
from astropy.table import Table
from jwst_gc_pipeline.photometry import f480m_reference_library as library


def measure(inputs, control, references, per_detector):
    from survey_f480m_reference_library import (
        CORE,
        RING,
        associations,
        catalog_at,
        local,
        rms,
        stamp,
    )

    with ExitStack() as stack:
        science, native, baseline = [
            stack.enter_context(fits.open(p))
            for p in (inputs["science"], inputs["residual"], control["residual"])
        ]
        library._validate_images(science, native)
        local._check_grid(science["SCI"], baseline["SCI"])
        geo = library.Geometry.read(science)
        pre, local_rows, local_patches = library._preterminal(
            inputs["residual"], native
        )
        local_deltas = {
            (int(r["x"]), int(r["y"])): p
            for r, p in zip(local_rows, local_patches)
            if np.max(abs(p)) > 1.0e-7
        }
        err = science["ERR"].data
        scene = local._scene_inputs(science["SCI"].data, pre, err)
        sources = {}
        for i in scene[4] if scene is not None else []:
            x, y = scene[2][i, 2:4].astype(int)
            det, _ = geo.signature(x, y)
            sources.setdefault(det or "mixed or unknown", []).append((i, x, y))
        sample = []
        for detector, entries in sorted(sources.items()):
            if detector == "mixed or unknown":
                continue
            order = sorted(entries, key=lambda e: (scene[2][e[0], 6], e[2], e[1]))
            # Equal-probability systematic sampling along ordered science brightness.
            # Pick each quantile midpoint before looking at either residual.
            n = min(per_detector, len(order))
            quantiles = ((np.arange(n) + 0.5) * len(order) / n).astype(int)
            for j in quantiles:
                i, x, y = order[j]
                count = np.sum(
                    scene[3]
                    & ((abs(scene[2][:, 2] - x) > 64) | (abs(scene[2][:, 3] - y) > 64))
                )
                sample.append((i, x, y, count))
        banks, reference_inventory = [], []
        if sample:
            for pair in references:
                ref, res = pair
                try:
                    bank = library.read_reference(ref, res, geo)
                except library.IncompatibleSamplingError:
                    reference_inventory.append([str(ref), "incompatible grid", 0])
                    continue
                reference_inventory.append(
                    [str(ref), "read", len(bank.models) if bank is not None else 0]
                )
                if bank is not None:
                    banks.append(bank)
        fits_rows, patches, trials = library._from_scene(scene, sample, err, geo, banks)
        deltas = {
            (int(row["x"]), int(row["y"])): p for row, p in zip(fits_rows, patches)
        }
        catalog, tree = catalog_at(inputs["catalog"], geo.wcs)
        rows, stamps = [], []
        for tr in trials:
            x, y = int(tr["x"]), int(tr["y"])
            sci, base, saved, raw = [
                stamp(im, x, y)
                for im in (
                    science["SCI"].data,
                    baseline["SCI"].data,
                    native["SCI"].data,
                    pre,
                )
            ]
            patch = np.zeros_like(raw)
            if (x, y) in deltas:
                patch[5:14, 5:14] = deltas[x, y]
            compatible = tr["external_peers"] >= library._MINIMUM_PEERS
            # A held-out rejection gives zero external correction. Preserve the native rendering
            # for footprints where the detector/roll reference library cannot be evaluated.
            trial_images = [
                raw - strength * patch if compatible else saved
                for strength in (0.5, 0.75, 1.0)
            ]
            blend = saved
            if (x, y) in deltas:
                delta = patch.copy()
                if (x, y) in local_deltas:
                    delta[5:14, 5:14] += local_deltas[x, y]
                    delta *= 0.5
                blend = raw - delta
            pos = geo.wcs.pixel_to_world(x, y)
            row = {
                "x": x,
                "y": y,
                "ra": pos.ra.deg,
                "dec": pos.dec.deg,
                "detector": tr["detector"],
                "peak": sci[9, 9],
                "local_peers": int(tr["local_peers"]),
                "external_peers": int(tr["external_peers"]),
                "decision": tr["decision"],
                "heldout_pixel_gain_pct": 100 * tr["cv_gain"],
                "control_core": rms(base, CORE),
                "native_fixed_core": rms(saved, CORE),
                "native_fixed_ring": rms(saved, RING),
            }
            for tag, im in zip(
                ("half", "three_quarters", "full", "blend"), [*trial_images, blend]
            ):
                val = rms(im, CORE)
                row[tag + "_core"] = val
                row[tag + "_vs_control_pct"] = 100 * (1 - val / row["control_core"])
                row[tag + "_vs_fixed_pct"] = 100 * (1 - val / row["native_fixed_core"])
            row["full_ring"] = rms(trial_images[-1], RING)
            row["gain_vs_fixed_pct"] = row["full_vs_fixed_pct"]
            (
                row["catalog_match"],
                row["is_saturated"],
                row["neighbor_distance_pixels"],
                row["neighbor_flux_ratio"],
            ) = associations(catalog, tree, x, y)
            rows.append(row)
            stamps.append([sci, base, saved, trial_images[-1]])
    stats = {
        "method": "fixed external references at three strengths, and equal-weight averaging with nonzero local corrections",
        "enrolled_by_detector": {str(d): len(v) for d, v in sources.items()},
        "sampling": f"up to {per_detector} sorted science-brightness quantile midpoints per single-detector footprint",
        "reference_inventory": reference_inventory,
        "bright_targets": sum(map(len, sources.values())),
        "sampled": len(trials),
        "matched_reference_count": int(
            np.count_nonzero(trials["external_peers"] >= library._MINIMUM_PEERS)
        ),
        "accepted": len(fits_rows),
        "published_mosaics": False,
    }
    if not rows:
        empty = Table(
            names=["x", "y", "detector", "ra", "dec", "gain_vs_fixed_pct"],
            dtype=["i4", "i4", "U12", "f8", "f8", "f8"],
        )
        return empty, [], stats
    table = Table(rows=rows)
    stats["by_detector"] = {}
    for det in sorted(set(table["detector"])):
        group = table[table["detector"] == det]
        stats["by_detector"][str(det)] = {"sampled": len(group), "strengths": {}}
        for tag in ("half", "three_quarters", "full", "blend"):
            gains = group[tag + "_vs_fixed_pct"]
            stats["by_detector"][str(det)]["strengths"][tag] = {
                "median_gain_vs_fixed_pct": float(np.median(gains)),
                "better_1pct": int(sum(gains > 1)),
                "worse_1pct": int(sum(gains < -1)),
                "median_gain_vs_control_pct": float(
                    np.median(group[tag + "_vs_control_pct"])
                ),
            }
    return table, stamps, stats
