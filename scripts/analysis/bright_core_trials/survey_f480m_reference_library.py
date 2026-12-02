"""Compare other-pointing reference fits to completed program 10678 full-field m7 products."""

import argparse
import hashlib
import json
import os
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS
from bright_detector_support import measure as detector_support
from jwst_gc_pipeline.photometry import adaptive_f480m as local
from jwst_gc_pipeline.photometry import f480m_reference_library as library
from scipy.spatial import cKDTree

OBSERVATIONS = ("068", "118", "135")
RADIUS = np.hypot(*np.mgrid[-9:10, -9:10])
CORE = RADIUS <= 3
RING = (RADIUS > 3) & (RADIUS <= 6)
SKY = (RADIUS > 6) & (RADIUS <= 9)


def single(folder, pattern):
    found = list(folder.glob(pattern))
    if len(found) != 1:
        raise ValueError(f"Expected one {pattern} in {folder}; found {len(found)}")
    return found[0]


def products(folder):
    directory = folder / "F480M/pipeline"
    return {
        "science": single(directory, "*-merged_data_i2d.fits"),
        "residual": single(
            directory, "*-merged*m7_daophot_basic_mergedcat_residual_i2d.fits"
        ),
        "model": single(
            directory, "*-merged*m7_daophot_basic_mergedcat_model_i2d.fits"
        ),
        "catalog": single(folder / "catalogs", "f480m*merged*m7*dao_basic_vetted.fits"),
    }


def read_campaign(root):
    fields, missing = {}, []
    for obs in OBSERVATIONS:
        pair = {}
        for arm in ("baseline", "candidate"):
            mark = root / f"survey-status/o{obs}/{arm}/m7.json"
            if not mark.exists():
                missing.append(f"o{obs}/{arm}/m7")
                continue
            phase = json.loads(mark.read_text())
            if any(
                phase[key] != value
                for key, value in {"stage": "m7", "arm": arm, "obs": obs}.items()
            ):
                raise ValueError(f"Invalid campaign marker {mark}")
            if phase["tree"] not in {"survey", "survey-registered"}:
                raise ValueError(f"Expected full survey products in {mark}")
            field = root / phase["tree"] / ("o" + obs) / arm
            verified = field / "verified-crossband.json"
            if not verified.exists():
                missing.append(f"o{obs}/{arm}/cross-band QA")
                continue
            catalogs = [Path(f) for f in json.loads(verified.read_text())]
            if not catalogs or any(not q.is_file() for q in catalogs):
                raise ValueError(f"Missing QA-verified catalogs from {verified}")
            inputs = products(field / "gc-treasury")
            with fits.open(inputs["science"]) as image:
                geometry = library.Geometry.read(image)
                if geometry.observations != {("10678", obs)}:
                    raise ValueError(f"Science provenance disagrees with {mark}")
                if set(geometry.detectors) != {"NRCALONG", "NRCBLONG"}:
                    raise ValueError(
                        f"Missing a full-field detector in {inputs['science']}"
                    )
            pair[arm] = inputs
        fields[obs] = pair
    return fields, missing


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def stamp(image, x, y):
    raw = image[y - 9 : y + 10, x - 9 : x + 10].astype(float)
    return raw - np.median(raw[SKY])


def rms(arr, mask):
    return float(np.sqrt(np.mean(arr[mask] ** 2)))


def catalog_at(catalog, wcs):
    table = Table.read(catalog)
    pixels = np.column_stack(wcs.world_to_pixel(table["skycoord"]))
    good = np.isfinite(pixels).all(axis=1)
    return table[good], cKDTree(pixels[good])


def associations(catalog, tree, x, y):
    distance, index = tree.query([x, y], distance_upper_bound=1.75)
    if not np.isfinite(distance):
        return False, False, np.nan, np.nan
    flux = float(catalog["flux"][index])
    if flux <= 0:
        return True, bool(catalog["is_saturated"][index]), np.nan, np.nan
    # Neighbor statistics are local to a 10-pixel radius, where the fitted scene is measured.
    others = [
        j
        for j in tree.query_ball_point([x, y], 10)
        if j != index and catalog["flux"][j] >= 0.03 * flux
    ]
    if not others:
        return True, bool(catalog["is_saturated"][index]), np.nan, np.nan
    separation = np.linalg.norm(tree.data[others] - [x, y], axis=1)
    closest = np.argmin(separation)
    return (
        True,
        bool(catalog["is_saturated"][index]),
        separation[closest],
        float(catalog["flux"][others[closest]]) / flux,
    )


def measurements(inputs, control, out, provenance):
    names = [
        ("x", "i4"),
        ("y", "i4"),
        ("detector", "U12"),
        ("ra", "f8"),
        ("dec", "f8"),
        ("local_peers", "i4"),
        ("external_peers", "i4"),
        ("heldout_pixel_gain_pct", "f8"),
        ("peak", "f8"),
        ("baseline_core", "f8"),
        ("native_fixed_core", "f8"),
        ("library_core", "f8"),
        ("baseline_ring", "f8"),
        ("native_fixed_ring", "f8"),
        ("library_ring", "f8"),
        ("gain_vs_fixed_pct", "f8"),
        ("core_error", "f8"),
        ("sky_scatter", "f8"),
        ("catalog_match", "?"),
        ("is_saturated", "?"),
        ("neighbor_distance_pixels", "f8"),
        ("neighbor_flux_ratio", "f8"),
    ]
    rows = Table(np.empty(0, dtype=names))
    if not provenance["incremental_nonzero"]:
        return rows, []
    with ExitStack() as stack:
        science, baseline, native, updated = [
            stack.enter_context(fits.open(p))
            for p in (
                inputs["science"],
                control["residual"],
                inputs["residual"],
                out / inputs["residual"].name,
            )
        ]
        for h in [baseline, native, updated]:
            local._check_grid(science["SCI"], h["SCI"])
        w = WCS(science["SCI"].header).celestial
        catalog, tree = catalog_at(inputs["catalog"], w)
        t = Table.read(out / "reference_trials.ecsv")
        stamps = []
        for trial in t[t["decision"] == "applied"]:
            x, y = int(trial["x"]), int(trial["y"])
            vals = [
                stamp(h["SCI"].data, x, y) for h in [science, baseline, native, updated]
            ]
            if np.array_equal(vals[2], vals[3]):
                continue
            position = w.pixel_to_world(x, y)
            core = [rms(v, CORE) for v in vals[1:]]
            ring = [rms(v, RING) for v in vals[1:]]
            err = science["ERR"].data[y - 9 : y + 10, x - 9 : x + 10]
            rows.add_row(
                (
                    x,
                    y,
                    trial["detector"],
                    position.ra.deg,
                    position.dec.deg,
                    trial["local_peers"],
                    trial["external_peers"],
                    100 * trial["cv_gain"],
                    vals[0][9, 9],
                    *core,
                    *ring,
                    100 * (1 - core[2] / core[1]),
                    rms(err, CORE),
                    1.4826 * np.median(abs(vals[2][SKY])),
                    *associations(catalog, tree, x, y),
                )
            )
            stamps.append(vals)
    return rows, stamps


def figure(obs, output, rows, stamps):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = np.argsort(rows["gain_vs_fixed_pct"], kind="stable")
    idx = order[np.linspace(0, len(order) - 1, min(6, len(order))).round().astype(int)]
    fig, axes = plt.subplots(
        len(idx), 4, figsize=(10, 2.4 * len(idx)), squeeze=False, layout="constrained"
    )
    for ax, title in zip(
        axes[0], ("Science", "m7 control", "Native fixed m7", "Other-pointing peers")
    ):
        ax.set_title(title)
    for axs, i in zip(axes, idx):
        science, *residuals = stamps[i]
        row = rows[i]
        axs[0].imshow(
            np.arcsinh(np.maximum(science, 0) / max(1, row["peak"] / 40)),
            cmap="gray",
            origin="lower",
        )
        covered = row["core_pixels_unsaturated_in_3"]
        annotation = f"({row['x']}, {row['y']})"
        if covered >= 0:
            annotation += f" · {covered}/29 unflagged"
        axs[0].set_xlabel(annotation)
        limit = max(1, np.nanpercentile(abs(np.array(residuals)), 99))
        for ax, residual in zip(axs[1:], residuals):
            artist = ax.imshow(
                residual, cmap="RdBu_r", origin="lower", vmin=-limit, vmax=limit
            )
            ax.set_xlabel(f"Core RMS {rms(residual, CORE):.2f}")
        fig.colorbar(artist, ax=axs[1:], shrink=0.7, label="MJy/sr")
        for ax in axs:
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle(f"10678 o{obs} F480M · matched residual scales within each row")
    fig.savefig(output, dpi=165)
    plt.close(fig)


def match_cutout_evidence(obs, rows, evidence, *, all_external=False):
    columns = (
        "cutout_match_arcsec",
        "cutout_five_to_one_gain_pct",
        "cutout_three_to_three_gain_pct",
        "cutout_worst_additional_companion_loss_fraction",
    )
    for name in columns:
        rows[name] = np.full(len(rows), np.nan)
    rows["cutout_companions_undetected_both"] = np.zeros(len(rows), dtype=int)
    if not len(rows) or "per_star" not in evidence:
        return
    stars = Table.read(evidence["per_star"])
    stars = stars[stars["obs"] == "o" + obs]
    truth = Table.read(evidence["per_injection"])
    truth = truth[(truth["obs"] == "o" + obs) & truth["undetected_in_both"]]
    variant = "frozen_all" if all_external else "external"
    response = (
        "frozen_all_terminal_change" if all_external else "extra_external_ref_response"
    )
    if (
        f"leave_one_out_{variant}_gain" not in stars.colnames
        or response not in truth.colnames
    ):
        return
    poses = SkyCoord(stars["ra"], stars["dec"], unit="deg")
    parents = SkyCoord(truth["parent_ra"], truth["parent_dec"], unit="deg")
    for row in rows:
        if row["detector"] != "NRCBLONG":
            continue
        pos = SkyCoord(float(row["ra"]), float(row["dec"]), unit="deg")
        dist = pos.separation(poses).arcsec
        found = np.flatnonzero(dist <= 0.063)
        if len(found) != 1:
            continue
        j = found[0]
        row["cutout_match_arcsec"] = dist[j]
        row["cutout_five_to_one_gain_pct"] = stars[f"leave_one_out_{variant}_gain"][j]
        row["cutout_three_to_three_gain_pct"] = stars[
            f"three_and_three_{variant}_gain"
        ][j]
        nearby = pos.separation(parents).arcsec <= 0.063
        row["cutout_companions_undetected_both"] = np.count_nonzero(nearby)
        if np.any(nearby):
            row["cutout_worst_additional_companion_loss_fraction"] = max(
                0.0, -np.min(truth[response][nearby])
            )


def evidence_from(root):
    for series in ("v4-satcut", "v3"):
        folder = root / series
        data = folder / "f480m_reference_library.json"
        rows = folder / "f480m_reference_library_stars.ecsv"
        injections = folder / "f480m_reference_library_injections.ecsv"
        if not all(p.is_file() for p in (data, rows, injections)):
            continue
        evidence = json.loads(data.read_text())
        alternate = folder / "terminal_external_strength.json"
        fixed_results = {}
        if alternate.is_file():
            strengths = json.loads(alternate.read_text())
            fixed_results = {
                k: value
                for k, value in strengths.items()
                if k.startswith("frozen_all_")
            }
        return {
            "independent_fixed_bank_strengths": fixed_results,
            "scope": f"Independent six-dither B2/BLONG cutout extractions, {series}; these are validation cohorts separate from the full fields",
            "data": str(data),
            "per_star": str(rows),
            "per_injection": str(injections),
            **{
                key: evidence[key]
                for key in (
                    "response_sample",
                    "additional_attenuation_over_0p2",
                    "worst_combined_response",
                    "local",
                    "external",
                    "leave_one_out_external",
                    "three_and_three_external",
                )
            },
        }
    return {"scope": "No independent cutout validation products present"}


def process(fields, output, evidence, open_native=None, *, sample_per_detector=0):
    inputs = []
    for obs in OBSERVATIONS:
        for arm, paths in fields[obs].items():
            files = list(paths.values())
            if arm == "candidate":
                residual = paths["residual"]
                if not all(
                    fits.getheader(residual).get(k) for k in ("ADAPTF48", "ADAPTERM")
                ):
                    raise ValueError(f"Expected terminal native fixed m7 in {residual}")
                files.append(residual.with_name(residual.stem + "_adaptive_stars.fits"))
            for path in files:
                stat = path.stat()
                inputs.append([str(path.resolve()), stat.st_size, stat.st_mtime_ns])
    fingerprint = {
        "source_files": inputs,
        "frozen_reference_sample_per_detector": sample_per_detector,
        "code_sha256": {
            f.name: digest(f)
            for f in (
                Path(__file__),
                Path(library.__file__),
                Path(__file__).with_name("bright_detector_support.py"),
                Path(__file__).with_name("f480m_fixed_bank_sample.py"),
                Path(local.__file__),
            )
        },
        "catalog_sha256": {
            f"o{obs}/{arm}": digest(fields[obs][arm]["catalog"])
            for obs in OBSERVATIONS
            for arm in ("baseline", "candidate")
        },
        "independent_evidence": evidence,
    }
    if output.exists():
        report = json.loads((output / "summary.json").read_text())
        if fingerprint != report["input_fingerprint"]:
            raise ValueError(
                f"Existing {output} uses a different set of inputs; choose a new output directory"
            )
        return report
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=output.parent, prefix=".survey-f480m-"
    ) as working:
        work = Path(working)
        survey = {}
        for obs in OBSERVATIONS:
            field = fields[obs]["candidate"]
            references = [
                (fields[z]["candidate"]["science"], fields[z]["candidate"]["residual"])
                for z in OBSERVATIONS
                if z != obs
            ]
            out = work / ("o" + obs)
            if sample_per_detector:
                from f480m_fixed_bank_sample import measure as measure_bank

                out.mkdir()
                rows, stamps, provenance = measure_bank(
                    field, fields[obs]["baseline"], references, sample_per_detector
                )
            else:
                provenance = library.apply_library(
                    field["science"],
                    field["residual"],
                    field["model"],
                    references,
                    out,
                    omit_unchanged=True,
                )
                rows, stamps = measurements(
                    field, fields[obs]["baseline"], out, provenance
                )
            provenance["native_detector_support"] = detector_support(
                rows, stamps, field["science"], CORE, open_native
            )
            match_cutout_evidence(
                obs, rows, evidence, all_external=bool(sample_per_detector)
            )
            rows.write(
                out / ("sampled.ecsv" if sample_per_detector else "affected.ecsv"),
                format="ascii.ecsv",
            )
            if len(rows):
                figure(obs, out / "before_after.png", rows, stamps)
            if not sample_per_detector:
                provenance["affected_science_peaks"] = len(rows)
            gains = rows["gain_vs_fixed_pct"]
            provenance["vs_native_fixed"] = {
                "gt_1pct_better": int(np.sum(gains > 1)),
                "gt_1pct_worse": int(np.sum(gains < -1)),
                "median_gain_pct": float(np.median(gains)) if len(gains) else None,
            }
            survey["o" + obs] = provenance
        for obs, pair in fields.items():
            for arm, files in pair.items():
                if (
                    digest(files["catalog"])
                    != fingerprint["catalog_sha256"][f"o{obs}/{arm}"]
                ):
                    raise RuntimeError(
                        f"Catalog changed during analysis: {files['catalog']}"
                    )
        report = {"input_fingerprint": fingerprint, "fields": survey}
        (work / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
        os.rename(work, output)
    return report


def main(open_native=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "campaign",
        type=Path,
        help="Directory holding survey-status, survey and survey-registered",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--check-ready",
        action="store_true",
        help="Check all six m7 and QA completions without writing products",
    )
    parser.add_argument(
        "--wait", action="store_true", help="Wait for all six arms, then run once"
    )
    parser.add_argument(
        "--external-sample",
        type=int,
        default=0,
        metavar="PER_DETECTOR",
        help="Evaluate a fixed other-pointing bank on up to this many bright stars per detector; write only tables and figures",
    )
    args = parser.parse_args()
    if args.external_sample < 0:
        parser.error("--external-sample must be positive or zero")
    root = args.campaign.resolve()
    while True:
        fields, missing = read_campaign(root)
        if not missing or not args.wait or args.check_ready:
            break
        time.sleep(30)
    if missing:
        print(json.dumps({"ready": False, "pending": missing}, indent=2))
        return 75
    if args.check_ready:
        print(json.dumps({"ready": True}))
        return 0
    output = args.output or root / "survey_metrics" / (
        "f480m-fixed-external-sample"
        if args.external_sample
        else "f480m-reference-library"
    )
    report = process(
        fields,
        output,
        evidence_from(root),
        open_native,
        sample_per_detector=args.external_sample,
    )
    if args.external_sample:
        print(
            json.dumps(
                {
                    "output": str(output.resolve()),
                    "fields": {
                        obs: d["vs_native_fixed"] for obs, d in report["fields"].items()
                    },
                },
                indent=2,
            )
        )
        return 0
    print(
        json.dumps(
            {
                "output": str(output.resolve()),
                "outcomes": {
                    obs: [
                        data["bright_targets"],
                        data["attempted"],
                        data["incremental_nonzero"],
                    ]
                    for obs, data in report["fields"].items()
                },
                "columns": [
                    "bright_targets",
                    "locally_short_of_peers",
                    "nonzero_extra_corrections",
                ],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
