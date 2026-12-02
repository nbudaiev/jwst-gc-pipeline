"""Retain final F212N detector renders at their normal cleanup barrier."""

import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np
from astropy.io import fits
from jwst_gc_pipeline.photometry.render_predictions import catalog_digest as digest


def _only(paths, description):
    paths = list(paths)
    if len(paths) != 1:
        raise ValueError(f"Expected one {description}, found {len(paths)}")
    return paths[0]


def _reference(path, root):
    path = Path(path)
    return {
        "path": str(path.relative_to(root)),
        "sha256": digest(path),
    }


def grids(records, options, base, pipeline):
    from astropy.nddata import NDData
    from jwst_gc_pipeline.reduction.filtering import get_fwhm

    originals = [Path(record["frame"]) for record in records]
    first = originals[0]
    with fits.open(first) as source:
        header = source[0].header
        instrument, date = header["INSTRUME"], header["DATE-OBS"]
        _, fwhm = get_fwhm(header)
    loader = pipeline._render_psf_grids(
        "F212N",
        options.proposal_id,
        str(options.field),
        options,
        date,
        str(base),
        instrument,
    )
    fingerprints = {}
    models = []
    for original in originals:
        detector = pipeline.frame_identity(str(original), field=str(options.field))[3]
        full = loader(detector)
        if detector not in fingerprints:
            h = hashlib.sha256()
            for data in (full.data, full.grid_xypos, full.oversampling):
                h.update(np.ascontiguousarray(data).tobytes())
            fingerprints[detector] = h.hexdigest()
        origin = pipeline._cutout_origin(str(original), options)
        if origin is None:
            raise ValueError(f"Lost detector coverage of {original}")
        dx, dy = origin
        if dx or dy:
            xy = [(x - dx, y - dy) for x, y in full.grid_xypos]
            model = type(full)(
                NDData(
                    np.asarray(full.data),
                    meta={"grid_xypos": xy, "oversampling": full.oversampling},
                )
            )
        else:
            model = full
        models.append(model)
    return models, pipeline._resolve_render_psf_shape(fwhm, models[0]), fingerprints


def capture(i2d, options, base, dest, pipeline, include_model=False):
    """Pin only the rendered native files named in this final mosaic's written ledger."""
    from jwst_gc_pipeline import retention

    i2d = Path(i2d).resolve()
    source = i2d.parent
    ledger = Path(retention.perframe_ledger_path(str(i2d)))
    record = json.loads(ledger.read_text())
    if (
        record["phase"] != "m7"
        or record["i2d"] != i2d.name
        or "clear-f212n-merged_" not in i2d.name
    ):
        raise ValueError("Expected the final merged F212N basic residual ledger")
    entries = record["frames"]
    if not entries or any(e["kind"] != "basic" for e in entries):
        raise ValueError("Expected one or more native basic-PSF records")
    frames = [Path(e["frame"]).name for e in entries]
    if len(set(frames)) != len(frames):
        raise ValueError("Duplicated input detector exposure in the ledger")
    field = str(options.field)
    cat_dir = source.parent.parent / "catalogs"
    catalog = _only(
        cat_dir.glob(f"f212n_merged_o{field}_*m7_dao_basic_vetted.fits"),
        "vetted merged M7 catalog",
    )
    data = _only(source.glob("*clear-f212n-merged_data_i2d.fits"), "science mosaic")
    grid = source / f"_mergedcat_grid_o{field}_f212n.asdf"
    _, shape, psfs = grids(entries, options, base, pipeline)
    dest = Path(dest).absolute()
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        old = json.loads((dest / "manifest.json").read_text())
        if (
            old["catalog"]["sha256"] != digest(catalog)
            or old["mosaic"]["sha256"] != digest(i2d)
            or old["ledger"]["sha256"] != digest(ledger)
            or old["with_model"] != include_model
        ):
            raise FileExistsError(
                f"Another retained extraction already exists at {dest}"
            )
        return dest
    with tempfile.TemporaryDirectory(prefix=".capture_f212n_", dir=dest.parent) as work:
        staging = Path(work) / "archive"
        staging.mkdir()

        def pin(path):
            p = Path(path)
            target = staging / p.name
            os.link(p.resolve(), target)
            return _reference(target, staging)

        fitted = sorted(source.parent.glob("*m7_daophot_basic_lblmerged.fits"))
        ids = {
            Path(fits.getheader(p, 1)["FILENAME"])
            .name.split("_cutout_")[0]
            .removesuffix(".fits")
            for p in fitted
        }
        expected = {Path(n).stem for n in frames}
        if ids != expected:
            raise ValueError(
                "Per-frame fitted catalogs and rendered detector inputs do not agree"
            )
        saved = []
        for entry in entries:
            native = [
                Path(p) if Path(p).is_absolute() else source / p
                for p in entry["rendered"]
            ]
            if len(native) != 2 or any(p.parent.resolve() != source for p in native):
                raise ValueError("Invalid rendered input list in the M7 ledger")
            info = {
                "frame": str(Path(entry["frame"]).resolve()),
                "residual": pin(native[0]),
            }
            if include_model:
                info["model"] = pin(native[1])
            saved.append(info)
        manifest = {
            "version": 1,
            "with_model": include_model,
            "frames": saved,
            "catalog": pin(catalog),
            "ledger": pin(ledger),
            "mosaic": pin(i2d),
            "science": pin(data),
            "grid": pin(grid),
            "fitted_catalogs": [pin(p) for p in fitted],
            "shape": list(shape),
            "psf_sha256": psfs,
            "field": field,
        }
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        os.rename(staging, dest)
    return dest


def peer_inputs(records, fitted_paths, ledger_dir):
    ordered_fits, ordered_raw = [], []
    for entry in records:
        original = Path(entry["frame"])
        ordered_fits.append(fitted_paths[original.stem])
        pair = [
            Path(p) if Path(p).is_absolute() else ledger_dir / p for p in entry["raw"]
        ]
        if len(pair) != 2 or not all(p.is_file() for p in pair):
            raise FileNotFoundError(
                f"Restore the two ordinary raw M7 inputs named in the ledger: {pair}"
            )
        ordered_raw.append(pair)
    return ordered_fits, ordered_raw


def replay(
    manifest_path,
    options,
    base,
    catalog,
    ledger,
    destination,
    include_model,
    pipeline,
    flux_multiplier=1.0,
    robust_dithers=False,
    method="crossdither",
):
    from astropy.coordinates import SkyCoord
    from astropy.table import Table
    from jwst_gc_pipeline.photometry.cross_dither_f212n import (
        write_cross_dither_products,
    )

    manifest_path = Path(manifest_path).resolve()
    manifest = json.loads(manifest_path.read_text())
    if manifest["version"] != 1 or manifest["field"] != str(options.field):
        raise ValueError("The retained extraction and requested observation differ")
    if include_model and not manifest["with_model"]:
        raise ValueError(
            "The retained extraction has only residuals. Use --without-model."
        )

    def checked(ref):
        p = manifest_path.parent / ref["path"]
        if digest(p) != ref["sha256"]:
            raise ValueError(f"Changed retained M7 input: {p}")
        return p

    cat = checked(manifest["catalog"])
    held_ledger = checked(manifest["ledger"])
    if digest(catalog) != digest(cat) or digest(ledger) != digest(held_ledger):
        raise ValueError(
            "Catalog or per-frame ledger differs from the captured M7 extraction"
        )
    mosaic = checked(manifest["mosaic"])
    science = checked(manifest["science"])
    grid = checked(manifest["grid"])
    records = manifest["frames"]
    models, shape, hashes = grids(records, options, base, pipeline)
    if list(shape) != manifest["shape"] or hashes != manifest["psf_sha256"]:
        raise ValueError(
            "The PSF grid or render extent differs from the original extraction"
        )
    native = []
    for e, model in zip(records, models):
        native.append(
            (
                str(checked(e["residual"])),
                str(checked(e["model"])) if include_model else None,
                model,
            )
        )
    bright = []
    fitted_paths = {}
    for ref in manifest["fitted_catalogs"]:
        fitted = checked(ref)
        t = Table.read(fitted)
        key = Path(t.meta["FILENAME"]).name.split("_cutout_")[0].removesuffix(".fits")
        fitted_paths[key] = fitted
        if "protected_f212n" in t.colnames:
            bright.extend(t["skycoord_centroid"][t["protected_f212n"]])
    name = mosaic.name.removesuffix("_i2d.fits")
    arguments = (
        Table.read(cat),
        str(science),
        str(grid),
        native,
        shape,
        str(destination),
        name,
        pipeline._resample_to_i2d,
        pipeline.save_residual_datamodel,
    )
    bright = SkyCoord(bright) if bright else None
    if method == "peer":
        from jwst_gc_pipeline.photometry.peer_f212n import write_peer_products

        inputs = json.loads(held_ledger.read_text())["frames"]
        if len(inputs) != len(records):
            raise ValueError(
                "The retained native list and input ledger have different lengths"
            )
        for entry, saved in zip(inputs, records):
            original = Path(entry["frame"])
            if original.resolve() != Path(saved["frame"]).resolve():
                raise ValueError(
                    "Detector order in the retained archive differs from the input ledger"
                )
        fits_for_frame, raw_for_frame = peer_inputs(
            inputs, fitted_paths, Path(ledger).parent
        )
        write_peer_products(
            *arguments, include_model, bright, fits_for_frame, raw_for_frame
        )
    else:
        write_cross_dither_products(
            *arguments,
            include_model=include_model,
            native_bright=bright,
            robust_dithers=robust_dithers,
            flux_multiplier=flux_multiplier,
        )
    return {
        "retained_manifest": str(manifest_path),
        "retained_manifest_sha256": digest(manifest_path),
        "catalog_sha256": digest(cat),
        "frame_count": len(records),
        "ordinary_m7_sha256": manifest["mosaic"]["sha256"],
        "native_frames_sha256_verified": True,
        "psf_model_sha256_verified": True,
        "flux_multiplier": flux_multiplier,
        "robust_dithers": bool(robust_dithers),
        "method": method,
    }
