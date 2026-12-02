"""Compare sky catalogs on a common field and optionally score blind injections.

Matched rows are mutual nearest neighbours inside the supplied sky radius.
Ambiguous rows count nearby candidates regardless of the mutual match. Fake-star
recovery additionally requires a new detection and a consistent flux. Injected
and real runs must share the same footprint, flux units and extraction settings.
"""

import argparse
import json
from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord, search_around_sky
from astropy.table import Table


def positions(table):
    if "skycoord" in table.colnames:
        return SkyCoord(table["skycoord"]).icrs
    return SkyCoord(table["ra"], table["dec"], unit="deg").icrs


def associate(left, right, radius):
    """Return indices in right (-1 for unmatched) and candidates per left row."""
    matched = np.full(len(left), -1, dtype=int)
    count = np.zeros(len(left), dtype=int)
    if len(left) and len(right):
        a, _, _, _ = search_around_sky(left, right, radius)
        count = np.bincount(a, minlength=len(left))
        idx, sep, _ = left.match_to_catalog_sky(right)
        back, _, _ = right.match_to_catalog_sky(left)
        mask = (back[idx] == np.arange(len(left))) & (sep <= radius)
        matched[mask] = idx[mask]
    return matched, count


def score(first, second, radius):
    left, right = positions(first), positions(second)
    idx, nl = associate(left, right, radius)
    ridx, nr = associate(right, left, radius)
    ok = idx >= 0
    if np.any(ok):
        delta = left[ok].separation(right[idx[ok]]).to_value(u.mas)
        q = np.percentile(delta, [50, 90]).tolist()
    else:
        q = [None, None]
    summary = {
        "baseline": len(left),
        "fixed": len(right),
        "matched": int(ok.sum()),
        "baseline_unmatched": int((~ok).sum()),
        "fixed_unmatched": int((ridx < 0).sum()),
        "baseline_with_multiple_candidates": int((nl > 1).sum()),
        "fixed_with_multiple_candidates": int((nr > 1).sum()),
        "median_offset_mas": q[0],
        "p90_offset_mas": q[1],
    }
    if "flux" in first.colnames and "flux" in second.colnames and ok.any():
        with np.errstate(divide="ignore", invalid="ignore"):
            ratios = np.asarray(second["flux"])[idx[ok]] / np.asarray(first["flux"])[ok]
        valid = np.isfinite(ratios) & (ratios > 0)
        summary["median_flux_ratio"] = (
            float(np.median(ratios[valid])) if valid.any() else None
        )
    return summary


def recovery(truth, original, injected, radius):
    source, old, new = map(positions, (truth, original, injected))
    idx, candidates = associate(source, new, radius)
    oldidx, _ = associate(new, old, radius)
    before = (
        search_around_sky(source, old, radius)[0] if len(source) and len(old) else []
    )
    preexisting = np.bincount(np.asarray(before, dtype=int), minlength=len(source)) > 0
    recovered = np.zeros(len(source), dtype=bool)
    measured = np.full(len(source), np.nan)
    ok = idx >= 0
    if ok.any():
        measured[ok] = np.asarray(injected["flux"])[idx[ok]]
        expected = np.asarray(truth["flux"], dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            dmag = np.abs(2.5 * np.log10(measured[ok] / expected[ok]))
        recovered[ok] = (oldidx[idx[ok]] < 0) & (dmag <= 0.75)
    result = truth.copy()
    result["preexisting"] = preexisting
    result["nearby_detections"] = candidates
    result["measured_flux"] = measured
    result["recovered"] = recovered & ~preexisting
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline", type=Path)
    p.add_argument("fixed", type=Path)
    p.add_argument("--radius-mas", required=True, type=float)
    p.add_argument("--truth", type=Path, help="Injected skycoord (or ra/dec) and flux")
    p.add_argument("--baseline-injected", type=Path)
    p.add_argument("--fixed-injected", type=Path)
    p.add_argument("--recovery-out", type=Path)
    args = p.parse_args()
    if args.radius_mas <= 0:
        p.error("A positive matching radius is required.")
    tests = [args.truth, args.baseline_injected, args.fixed_injected, args.recovery_out]
    if any(tests) and not all(tests):
        p.error(
            "Injection scoring requires truth, both injected catalogs and recovery-out."
        )
    radius = args.radius_mas * u.mas
    catalogs = [Table.read(f) for f in (args.baseline, args.fixed)]
    print(json.dumps(score(*catalogs, radius), indent=2))
    if args.truth:
        truth = Table.read(args.truth)
        for label, original, altered in zip(
            ("baseline", "fixed"), catalogs, tests[1:3]
        ):
            measured = recovery(truth, original, Table.read(altered), radius)
            for key in (
                "preexisting",
                "nearby_detections",
                "measured_flux",
                "recovered",
            ):
                truth[f"{label}_{key}"] = measured[key]
        truth.write(args.recovery_out, overwrite=True)


if __name__ == "__main__":
    main()
