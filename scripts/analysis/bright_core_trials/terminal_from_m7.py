"""Render an experimental F212N product from an existing M7 extraction.

Use the original merged F212N vetted catalog, its final per-frame input ledger,
the extraction options JSON or standard pipeline log, and the run's PSF cache.
All intermediate products are constructed in a private output directory.
"""

import argparse
import ast
import hashlib
import json
import shutil
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace


def _options(path):
    if path.suffix.lower() == ".json":
        return json.loads(path.read_text())
    with path.open() as log:
        for line in log:
            if ": options: {" in line:
                return ast.literal_eval(line.split(": options: ", 1)[1])
    raise ValueError(f"Could not find the extraction options in {path}")


def main():
    import numpy as np
    from astropy.io import fits
    from jwst_gc_pipeline.photometry import crowdsource_catalogs_long as pipeline

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--base", required=True, type=Path, help="Extraction base containing psfs/"
    )
    p.add_argument("--catalog", required=True, type=Path)
    p.add_argument(
        "--ledger", required=True, type=Path, help="Final F212N per-frame input JSON"
    )
    p.add_argument(
        "--options", required=True, type=Path, help="Production options JSON or log"
    )
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--without-model", action="store_true")
    p.add_argument(
        "--reuse-rendered",
        type=Path,
        metavar="MANIFEST",
        help="Use verified final detector renders retained by capture_f212n_m7.py",
    )
    p.add_argument(
        "--flux-multiplier",
        type=float,
        default=1.0,
        help="Fraction of the usual damped primary flux update, from 0 to 1",
    )
    p.add_argument(
        "--robust-dithers",
        action="store_true",
        help="Downweight an anomalous training dither using its stellar core RMS",
    )
    p.add_argument(
        "--method",
        choices=("crossdither", "peer"),
        default="crossdither",
        help="Train a common target offset across dithers or a frame offset from other stars",
    )
    a = p.parse_args()
    if a.method == "peer" and (a.flux_multiplier != 1.0 or a.robust_dithers):
        p.error("--method peer uses its own fixed calibration settings")
    if not 0.0 <= a.flux_multiplier <= 1.0:
        p.error("--flux-multiplier must be between zero and one")
    if (a.flux_multiplier != 1.0 or a.robust_dithers) and not a.reuse_rendered:
        p.error("--flux-multiplier requires a verified --reuse-rendered manifest")
    opts = SimpleNamespace(**_options(a.options))
    opts.cross_dither_f212n = True
    opts.mergedcat_render_audit = False
    opts.iteration_label = "m7"
    opts.use_iter3_residual_bg = True
    if getattr(opts, "mergedcat_render_predictions", None):
        p.error(
            "Cross-dither fitting currently requires the unchanged merged catalog as the PSF reference."
        )
    catalog, ledger = a.catalog.resolve(), a.ledger.resolve()
    source = ledger.parent
    entries = [
        row
        for row in json.loads(ledger.read_text())["frames"]
        if row["kind"] == "basic"
    ]
    if not entries:
        p.error("The M7 ledger contains no basic-PSF detector records")
    if a.reuse_rendered:
        from retained_f212n import replay

        a.output.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=a.output, prefix=".terminal_f212n_") as d:
            work = Path(d)
            result = replay(
                a.reuse_rendered,
                opts,
                a.base.resolve(),
                catalog,
                ledger,
                work,
                not a.without_model,
                pipeline,
                flux_multiplier=a.flux_multiplier,
                robust_dithers=a.robust_dithers,
                method=a.method,
            )
            (work / "crossdither_provenance.json").write_text(
                json.dumps(result, indent=2) + "\n"
            )
            expected = list(work.glob(f"*mergedcat_{a.method}_*_i2d.fits"))
            expected.extend(work.glob(f"*{a.method}_offsets.ecsv"))
            expected.append(work / "crossdither_provenance.json")
            if len(expected) != (3 if a.without_model else 4):
                raise RuntimeError(
                    "Missing terminal products from the retained-render replay"
                )
            if any((a.output / f.name).exists() for f in expected):
                raise FileExistsError(
                    f"Choose a new output directory for the terminal products: {a.output}"
                )
            for file in expected:
                file.replace(a.output / file.name)
        return
    science = list(source.glob("*clear-f212n-merged_data_i2d.fits"))
    if len(science) != 1:
        p.error(f"Expected one final F212N science mosaic in {source}")
    a.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=a.output, prefix=".terminal_f212n_") as work:
        scratch = Path(work)
        band = scratch / "F212N" / "pipeline"
        band.mkdir(parents=True)
        fitted_paths = {}
        for fitted in source.parent.glob("*m7_daophot_basic_lblmerged.fits"):
            (band.parent / fitted.name).symlink_to(fitted)
            if a.method == "peer":
                original = Path(fits.getheader(fitted, 1)["FILENAME"]).name
                fitted_paths[original.split("_cutout_")[0].removesuffix(".fits")] = (
                    fitted
                )
        writer = None
        if a.method == "peer":
            from jwst_gc_pipeline.photometry.peer_f212n import write_peer_products
            from retained_f212n import peer_inputs

            native_fits, raw_pairs = peer_inputs(entries, fitted_paths, source)
            writer = partial(
                write_peer_products, fitted_paths=native_fits, raw_pairs=raw_pairs
            )
        inputs = set(science)
        for e in entries:
            inputs.update(
                Path(f).resolve() if Path(f).is_absolute() else (source / f).resolve()
                for f in e["raw"]
            )
            original = Path(e["frame"])
            if getattr(opts, "cutout_region", ""):
                name = original.name.replace(
                    ".fits", f"_cutout_{pipeline._cutout_label_for(opts)}.fits"
                )
                inputs.add(source / name)
        inputs.update(source.glob("*_m7_*satstar_model.fits"))
        inputs.update(source.glob("*_m7_satstar_catalog.fits"))
        for f in inputs:
            if not f.is_file():
                raise FileNotFoundError(f"Final M7 replay requires {f}")
            (band / f.name).symlink_to(f)
        pipeline.build_mergedcat_residuals(
            str(scratch),
            str(a.base.resolve()),
            str(catalog),
            "F212N",
            opts.proposal_id,
            str(opts.field),
            "merged",
            opts,
            [e["frame"] for e in entries],
            "m7",
            ["basic"],
            pupil="clear",
            satstar_label="m7",
            write_model_i2d=not a.without_model,
            terminal_f212n_writer=writer,
        )
        original = list(source.glob("*m7_daophot_basic_mergedcat_residual_i2d.fits"))
        clean = list(band.glob("*m7_daophot_basic_mergedcat_residual_i2d.fits"))
        if len(original) != 1 or len(clean) != 1:
            raise RuntimeError(
                "Cannot identify the archived and replayed ordinary M7 residuals"
            )
        compared = 0
        mismatched = 0
        maximum = 0.0
        with (
            fits.open(original[0], memmap=True) as h0,
            fits.open(clean[0], memmap=True) as h1,
        ):
            b, r = h0["SCI"].data, h1["SCI"].data
            if b.shape != r.shape:
                raise ValueError(
                    "The archived and replayed ordinary mosaics have different shapes"
                )
            for y in range(0, b.shape[0], 128):
                rb, rr = b[y : y + 128], r[y : y + 128]
                mask = np.isfinite(rb) & np.isfinite(rr)
                compared += int(mask.sum())
                mismatched += int(
                    np.sum(~np.isclose(rb, rr, atol=0.003, rtol=3e-5, equal_nan=True))
                )
                if mask.any():
                    maximum = max(maximum, float(np.max(np.abs(rb[mask] - rr[mask]))))
        if mismatched:
            raise ValueError(
                f"The ordinary M7 replay differs in {mismatched} pixels (max {maximum:g} MJy/sr). "
                "Check the original options, PSF grids and calibration context."
            )
        provenance = {
            "method": a.method,
            "catalog": str(catalog),
            "catalog_sha256": hashlib.sha256(catalog.read_bytes()).hexdigest(),
            "perframe_ledger": str(ledger),
            "frame_count": len(entries),
            "ordinary_m7_validation": {
                "finite_pixels": compared,
                "max_abs_diff_mjysr": maximum,
            },
        }
        products = list(band.glob(f"*mergedcat_{a.method}_*_i2d.fits"))
        products += list(band.glob(f"*{a.method}_offsets.ecsv"))
        expected = 2 if a.without_model else 3
        if len(products) != expected:
            raise RuntimeError(
                f"Expected {expected} terminal outputs in {band}, found {products}"
            )
        for output in products:
            dest = a.output / output.name
            if dest.exists():
                raise FileExistsError(
                    f"Choose a new output directory, {dest} already exists."
                )
        for output in products:
            shutil.move(output, a.output / output.name)
        (a.output / "crossdither_provenance.json").write_text(
            json.dumps(provenance, indent=2) + "\n"
        )


if __name__ == "__main__":
    main()
