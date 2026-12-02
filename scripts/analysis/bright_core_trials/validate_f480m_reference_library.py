"""Score terminal F480M subtraction on independent dither splits with a shared m7 catalog."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from astropy.io import fits
from astropy.table import Table
from scipy.ndimage import maximum_filter

from jwst_gc_pipeline.photometry import adaptive_f480m as local
from jwst_gc_pipeline.photometry.f480m_reference_library import (
    Geometry,
    _preterminal,
    external_corrections,
    read_reference,
)


def combine(data, weight, indices):
    good = weight[indices] > 0
    w = np.where(good, weight[indices], 0)
    numerator = np.where(good, data[indices] * w, 0).sum(axis=0)
    denominator = w.sum(axis=0)
    return np.divide(
        numerator,
        denominator,
        out=np.full(denominator.shape, np.nan),
        where=denominator > 0,
    )


def sample(science, residual, coverage):
    s = np.where(np.isfinite(science), science, -np.inf)
    yx = np.argwhere((s == maximum_filter(s, 5)) & (s >= 390))
    rad = np.hypot(np.arange(-9, 10)[:, None], np.arange(-9, 10))
    ann = (rad > 6) & (rad <= 9)
    rows = []
    for y, x in yx:
        if min(x, y, s.shape[1] - x - 1, s.shape[0] - y - 1) < 9 or coverage[y, x] < 2:
            continue
        sl = np.s_[y - 9 : y + 10, x - 9 : x + 10]
        data, rr = science[sl], residual[sl]
        if not np.isfinite(data + rr).all():
            continue
        peak = data[9, 9] - np.median(data[ann])
        if peak >= 390:
            rows.append((x, y, peak))
    return Table(rows=rows, names=("x", "y", "peak_mjy_sr"), dtype=("i4", "i4", "f8"))


def measure(table, name, plane):
    axis = np.arange(-9, 10)
    rad = np.hypot(axis[:, None], axis)
    core = []
    ring = []
    for row in table:
        x, y = row["x"], row["y"]
        patch = plane[y - 9 : y + 10, x - 9 : x + 10]
        patch = patch - np.median(patch[(rad > 6) & (rad <= 9)])
        core.append(np.sqrt(np.mean(patch[rad <= 3] ** 2)))
        ring.append(np.sqrt(np.mean(patch[(rad > 3) & (rad <= 6)] ** 2)))
    table[name + "_core"] = core
    table[name + "_ring"] = ring


def load_dithers(pairs, output_wcs, target):
    values = [[] for _ in range(5)]
    for i, (science, residual) in enumerate(pairs):
        with TemporaryDirectory() as tmp:
            if output_wcs:
                from jwst_gc_pipeline.photometry.crowdsource_catalogs_long import (
                    _resample_to_i2d,
                )

                science, residual = [
                    _resample_to_i2d(
                        [str(f)],
                        tmp,
                        f"dither{i}_{label}",
                        crop_to_data=False,
                        output_wcs=str(output_wcs),
                    )
                    for f, label in [(science, "science"), (residual, "residual")]
                ]
            with fits.open(science) as sh, fits.open(residual) as rh:
                local._check_grid(target, sh["SCI"])
                local._check_grid(target, rh["SCI"])
                sc, rs, err, ws, wr = [
                    x.data.astype(float)
                    for x in (sh["SCI"], rh["SCI"], sh["ERR"], sh["WHT"], rh["WHT"])
                ]
                ws[~np.isfinite(sc + ws) | (ws <= 0)] = 0
                wr[~np.isfinite(rs + wr) | (wr <= 0)] = 0
                for store, arr in zip(values, (sc, rs, err, ws, wr)):
                    store.append(arr)
    return [np.asarray(a) for a in values]


def run(science, residual, references, dithers, output, output_wcs=None):
    if len(dithers) < 4:
        raise ValueError("At least four dithers are needed to compare split halves")
    if output.exists():
        raise FileExistsError(output)
    with fits.open(science) as sh, fits.open(residual) as rh:
        pre, _, _ = _preterminal(residual, rh)
        geometry = Geometry.read(sh)
        banks = [read_reference(s, r, geometry) for s, r in references]
        banks = [b for b in banks if b is not None]
        data, res, err, ws, wr = load_dithers(dithers, output_wcs, sh["SCI"])
        ids = np.arange(len(dithers))
        combined = combine(res, wr, ids)
        maxima = {}
        for key, paired in [
            ("science", (sh["SCI"].data, combine(data, ws, ids))),
            ("residual", (pre, combined)),
        ]:
            a, b = paired
            if not np.array_equal(np.isfinite(a), np.isfinite(b)) or not np.allclose(
                a, b, atol=0.03, rtol=5.0e-7, equal_nan=True
            ):
                raise ValueError(
                    f"Single-dither weighted sum failed to reproduce {key}. Check WCS, weights and CRDS context."
                )
            maxima[key] = float(np.nanmax(abs(a - b)))
        stars = sample(sh["SCI"].data, combined, np.sum(ws > 0, axis=0))
        measure(stars, "baseline", combined)
        summary = {
            "n_stars": len(stars),
            "single_dither_max_reconstruction_error_mjy_sr": maxima,
        }
        for name, folds in [
            ("leave_one_out", [[i] for i in ids]),
            ("alternate_halves", [ids[::2], ids[1::2]]),
        ]:
            local_only = res.copy()
            with_refs = res.copy()
            for held in folds:
                train = np.setdiff1d(ids, held)
                sc, rr = combine(data, ws, train), combine(res, wr, train)
                weight = ws[train].sum(axis=0)
                variance = np.where(
                    ws[train] > 0, (ws[train] * err[train]) ** 2, 0
                ).sum(axis=0)
                sigma = np.divide(
                    np.sqrt(variance),
                    weight,
                    out=np.full_like(weight, np.nan),
                    where=weight > 0,
                )
                ordinary, local_patch = local.measure_corrections(
                    sc, rr, sigma, terminal=True
                )
                external, extra_patch, _ = external_corrections(
                    sc, rr, sigma, geometry, banks, zip(ordinary["x"], ordinary["y"])
                )
                for j in held:
                    local.add_to_render(local_only[j], ordinary, local_patch, sign=-1)
                    with_refs[j] = local_only[j]
                    local.add_to_render(with_refs[j], external, extra_patch, sign=-1)
            for suffix, frames in [
                ("local", local_only),
                ("with_references", with_refs),
            ]:
                trial = name + "_" + suffix
                measure(stars, trial, combine(frames, wr, ids))
                gain = 100 * (1 - stars[trial + "_core"] / stars["baseline_core"])
                stars[trial + "_core_gain_pct"] = gain
                summary[trial] = {
                    "median_gain_pct": float(np.median(gain)) if len(gain) else None,
                    "improved_gt_1pct": int(np.sum(gain > 1)),
                    "worse_gt_1pct": int(np.sum(gain < -1)),
                }
    output.parent.mkdir(parents=True, exist_ok=True)
    stars.write(output, format="ascii.ecsv")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("science", type=Path)
    p.add_argument("residual", type=Path)
    p.add_argument(
        "output",
        type=Path,
        help="New ECSV file with paired measurements for every eligible science peak",
    )
    p.add_argument(
        "--reference",
        nargs=2,
        action="append",
        required=True,
        metavar=("SCIENCE", "RESIDUAL"),
    )
    p.add_argument(
        "--dither",
        nargs=2,
        action="append",
        required=True,
        metavar=("SCIENCE", "M7_RESIDUAL"),
        help="One detector exposure and its residual from rendering the final catalog; repeat in exposure order",
    )
    p.add_argument(
        "--output-wcs",
        type=Path,
        help="Archived output GWCS ASDF. Omit for already drizzled single-exposure pairs.",
    )
    a = p.parse_args()
    run(a.science, a.residual, a.reference, a.dither, a.output, a.output_wcs)
