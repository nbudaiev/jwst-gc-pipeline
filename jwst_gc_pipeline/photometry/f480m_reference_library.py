"""Terminal F480M corrections for bright stars with too few local PSF references."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord, search_around_sky
from astropy.io import fits
from astropy.table import Table, vstack
from astropy.wcs import WCS

from . import adaptive_f480m as local
from .bright_scene import CORE, FOLDS, RAD, RING, peer_features, predict, source_design

# These windows limit sub-pixel rotation and scale mismatch across the 3-pixel correction.
_GRID_TOLERANCE = 0.001
_ROLL_TOLERANCE_DEGREES = 0.05
_MINIMUM_PEERS = 12
_CORE = RAD <= 3
_TAPER = np.clip(3 - RAD, 0, 1)
_TAPER = _TAPER**2 * (3 - 2 * _TAPER)


def _angle_difference(first, second):
    return (first - second + 180) % 360 - 180


def _detector_name(name):
    return {"NRCA5": "NRCALONG", "NRCB5": "NRCBLONG"}.get(name, name)


def _rms(data, mask):
    return np.sqrt(np.mean(data[mask] ** 2))


@dataclass
class Geometry:
    wcs: WCS
    grid: np.ndarray
    observations: frozenset
    detectors: np.ndarray
    roll: np.ndarray
    context: np.ndarray | None

    @classmethod
    def read(cls, image):
        header = image[0].header
        if (
            header.get("FILTER", "").upper() != "F480M"
            or header.get("INSTRUME", "").upper() != "NIRCAM"
        ):
            raise ValueError(
                "Reference-library photometry requires NIRCam F480M images"
            )
        if header.get("PUPIL", "").upper() != "CLEAR":
            raise ValueError(
                "The reference library supports the clear-pupil imaging mode"
            )
        wcs = WCS(image["SCI"].header).celestial
        has_table = "HDRTAB" in image
        if has_table:
            table = image["HDRTAB"].data
            keys = {"DETECTOR", "PA_APER", "OBSERVTN", "PROGRAM"}
            if not keys.issubset(table.names):
                raise ValueError(
                    f"HDRTAB lacks reference metadata {sorted(keys - set(table.names))}"
                )
            names = table["DETECTOR"]
            roll = np.array(table["PA_APER"], dtype=float)
            observations = frozenset(
                zip(map(str, table["PROGRAM"]), map(str, table["OBSERVTN"]))
            )
        else:
            # A primary detector keyword can be copied from the first exposure
            # in a combined mosaic. Without contributor metadata no tile is verified.
            names = []
            roll = np.empty(0, dtype=float)
            observations = frozenset()
        names = np.array([_detector_name(str(n).strip().upper()) for n in names])
        ctx = image["CON"].data if has_table and "CON" in image else None
        if ctx is not None and ctx.ndim == 2:
            ctx = ctx[None]
        if ctx is not None and (
            ctx.shape[1:] != image["SCI"].shape or ctx.shape[0] * 32 < len(names)
        ):
            raise ValueError(
                "Drizzle context does not match the science image and contributing exposures"
            )
        return cls(wcs, wcs.pixel_scale_matrix, observations, names, roll, ctx)

    def signature(self, x, y):
        # Resample appends each HDRTAB row immediately after adding that exposure to the drizzle context.
        # Require a single detector across the full possible correction support.
        if self.context is None:
            indices = np.arange(len(self.detectors))
        else:
            region = self.context[:, y - 3 : y + 4, x - 3 : x + 4]
            mask = np.bitwise_or.reduce(
                region.reshape(len(region), -1).astype(np.uint32), axis=1
            )
            indices = [
                j
                for j in range(len(self.detectors))
                if (int(mask[j // 32]) >> (j % 32)) & 1
            ]
        if not len(indices):
            return "", np.nan
        det = np.unique(self.detectors[indices])
        angles = self.roll[indices]
        differences = _angle_difference(angles, angles[0])
        if (
            len(det) != 1
            or det[0] not in ("NRCALONG", "NRCBLONG")
            or not np.isfinite(angles).all()
            or np.ptp(differences) > _ROLL_TOLERANCE_DEGREES
        ):
            return "", np.nan
        return det[0], float((angles[0] + np.mean(differences)) % 360)

    def same_grid_sampling(self, other):
        return (
            np.linalg.norm(self.grid - other.grid) / np.linalg.norm(self.grid)
            <= _GRID_TOLERANCE
        )


@dataclass
class ReferenceStamps:
    models: np.ndarray
    residuals: np.ndarray
    labels: np.ndarray
    detectors: np.ndarray
    roll: np.ndarray
    sky: SkyCoord


def _preterminal(residual_path, residual):
    if residual[0].header.get("ADAPTF48"):
        if not residual[0].header.get("ADAPTERM"):
            raise ValueError("An existing adaptive correction must be terminal")
        rows, patches = local.read_correction(residual_path)
        pre = np.array(residual["SCI"].data, dtype=float, copy=True)
        local.add_to_render(pre, rows, patches, sign=1)
        return pre, rows, patches
    return residual["SCI"].data, None, None


def _validate_images(science, residual):
    local._check_grid(science["SCI"], residual["SCI"])
    for product in (science, residual):
        h = product[0].header
        if (
            h.get("FILTER", "").upper() != "F480M"
            or h.get("INSTRUME", "").upper() != "NIRCAM"
        ):
            raise ValueError(
                "The science and rendered products must both be NIRCam F480M"
            )
        if u.Unit(product["SCI"].header.get("BUNIT", "")) != u.MJy / u.sr:
            raise ValueError("Reference-library renders require units of MJy/sr")


class IncompatibleSamplingError(ValueError):
    """The science and reference have different pixel scales or angular orientations."""


def read_reference(science_path, residual_path, target_geometry):
    with fits.open(science_path) as science, fits.open(residual_path) as residual:
        _validate_images(science, residual)
        geometry = Geometry.read(science)
        if target_geometry.observations & geometry.observations:
            raise ValueError(
                "A reference observation also contributes to the target mosaic"
            )
        if not target_geometry.same_grid_sampling(geometry):
            raise IncompatibleSamplingError(
                "Target and reference grid scales or orientations differ"
            )
        pre, _, _ = _preterminal(residual_path, residual)
        scene = local._scene_inputs(science["SCI"].data, pre, science["ERR"].data)
        if scene is None:
            return None
        models, residuals, labels, donors, _, _ = scene
        idx = np.flatnonzero(donors)
        if not len(idx):
            return None
        xy = labels[idx, 2:4].astype(int)
        det, roll = zip(*(geometry.signature(x, y) for x, y in xy))
        return ReferenceStamps(
            models[idx],
            residuals[idx],
            labels[idx],
            np.array(det),
            np.array(roll),
            geometry.wcs.pixel_to_world(*xy.T),
        )


def _local_shortages(scene, existing_xy):
    if scene is None:
        return []
    _, _, labels, donors, targets, _ = scene
    existing_xy = set(existing_xy)
    shortages = []
    for i in targets:
        x, y = labels[i, 2:4].astype(int)
        if (x, y) in existing_xy:
            continue
        local_count = np.count_nonzero(
            donors & ((abs(labels[:, 2] - x) > 64) | (abs(labels[:, 3] - y) > 64))
        )
        if local_count < _MINIMUM_PEERS:
            shortages.append((i, x, y, local_count))
    return shortages


def external_corrections(science, residual, error, geometry, libraries, existing_xy=()):
    """Use unrelated pointings only for targets disqualified by the local donor count."""
    scene = local._scene_inputs(science, residual, error)
    return _from_scene(
        scene, _local_shortages(scene, existing_xy), error, geometry, libraries
    )


def _from_scene(scene, shortages, error, geometry, libraries):
    names = (
        "x",
        "y",
        "detector",
        "local_peers",
        "external_peers",
        "cv_gain",
        "decision",
    )
    attempts = Table(names=names, dtype=["i4", "i4", "U12", "i4", "i4", "f8", "U26"])
    rows, patches = [], []
    if not shortages or not libraries:
        for _, x, y, local_count in shortages:
            detector, _ = geometry.signature(x, y)
            reason = (
                "insufficient matched peers" if detector else "mixed detector or roll"
            )
            attempts.add_row((x, y, detector, local_count, 0, np.nan, reason))
        return (
            Table(np.empty(0, dtype=local._DTYPE)),
            np.empty((0, 9, 9), "f4"),
            attempts,
        )
    native_models, native_residuals, native_labels, _, _, crowds = scene
    models = np.concatenate([native_models, *(t.models for t in libraries)])
    residuals = np.concatenate([native_residuals, *(t.residuals for t in libraries)])
    labels = np.concatenate([native_labels, *(t.labels for t in libraries)])
    features = peer_features(models, labels)
    det = np.concatenate([t.detectors for t in libraries])
    roll = np.concatenate([t.roll for t in libraries])
    sky = SkyCoord(
        np.concatenate([t.sky.ra.deg for t in libraries]),
        np.concatenate([t.sky.dec.deg for t in libraries]),
        unit="deg",
    )
    distance_limit = 64 * np.sqrt(abs(np.linalg.det(geometry.grid))) * u.deg
    # Adjacent observations can contain the same star. Count each sky source
    # just once per detector when selecting morphology references.
    left, right, _, _ = search_around_sky(sky, sky, distance_limit / 32)
    repeated = (left < right) & (det[left] == det[right])
    left, right = left[repeated], right[repeated]
    for i, x, y, local_n in shortages:
        detector, angle = geometry.signature(x, y)
        eligible = (det == detector) & (
            abs(_angle_difference(roll, angle)) <= _ROLL_TOLERANCE_DEGREES
        )
        eligible &= sky.separation(geometry.wcs.pixel_to_world(x, y)) > distance_limit
        eligible[right[eligible[left] & eligible[right]]] = False
        refs = np.flatnonzero(eligible) + len(native_labels)
        cv_gain = np.nan
        if not detector:
            reason = "mixed detector or roll"
        elif len(refs) < _MINIMUM_PEERS:
            reason = "insufficient matched peers"
        else:
            sigma = error[y - 10 : y + 11, x - 10 : x + 11]
            design = source_design(
                "F480M", refs, residuals, models, features, i, labels, sigma
            )
            r, peak = residuals[i], labels[i, 7]
            z = r / peak
            held = np.zeros_like(z)
            for fold in range(4):
                test = FOLDS == fold
                predicted = peak * predict(z, design, ~test, adaptive=True) * _TAPER
                held[test] = predicted[test]
            before, after = np.linalg.norm(r[_CORE]), np.linalg.norm((r - held)[_CORE])
            cv_gain = 1 - after / before if before > 0 else 0.0
            reason = "no held-out improvement"
            if cv_gain > 0:
                delta = (
                    peak
                    * predict(z, design, np.ones(z.shape, bool), adaptive=True)
                    * _TAPER
                )
                after = r - delta
                rows.append(
                    (
                        x,
                        y,
                        labels[i, 6],
                        _rms(r, CORE),
                        _rms(after, CORE),
                        _rms(r, RING),
                        _rms(after, RING),
                        _rms(r - held, CORE),
                        crowds[i],
                    )
                )
                patches.append(delta[6:15, 6:15])
                reason = "applied"
        attempts.add_row((x, y, detector, local_n, len(refs), cv_gain, reason))
    return (
        Table(np.array(rows, dtype=local._DTYPE)),
        np.asarray(patches, dtype="f4").reshape(-1, 9, 9),
        attempts,
    )


def _private_copy(source, dest):
    # clonefile on APFS preserves independent inodes, sharing untouched mosaic blocks.
    if sys.platform == "darwin":
        copied = subprocess.run(
            ["/bin/cp", "-c", source, dest], capture_output=True, check=False
        )
        if copied.returncode == 0:
            return
    shutil.copyfile(source, dest)


def apply_library(
    science_path,
    residual_path,
    model_path,
    references,
    output_dir,
    *,
    omit_unchanged=False,
):
    """Create a separate residual, inverse model, cumulative sparse correction and provenance."""
    science_path, residual_path, model_path, output_dir = map(
        Path, (science_path, residual_path, model_path, output_dir)
    )
    references = [(Path(s), Path(r)) for s, r in references]
    if not references or len({s.resolve() for s, _ in references}) != len(references):
        raise ValueError("Supply one or more distinct reference science/residual pairs")
    if output_dir.exists():
        raise FileExistsError(output_dir)
    if residual_path.name == model_path.name:
        raise ValueError("Residual and model output filenames must be distinct")
    with ExitStack() as stack:
        sh, rh, mh = [
            stack.enter_context(fits.open(p))
            for p in (science_path, residual_path, model_path)
        ]
        _validate_images(sh, rh)
        _validate_images(sh, mh)
        if rh[0].header.get("REFLIB48") or mh[0].header.get("REFLIB48"):
            raise ValueError(
                "The target already contains a reference-library correction"
            )
        if rh[0].header.get("ADAPID") != mh[0].header.get("ADAPID"):
            raise ValueError(
                "Target model and residual have different correction identifiers"
            )
        geometry = Geometry.read(sh)
        pre, prior_rows, prior_patches = _preterminal(residual_path, rh)
        already_local = prior_rows is not None
        if not already_local:
            prior_rows, prior_patches = local.measure_corrections(
                sh["SCI"].data, pre, sh["ERR"].data, terminal=True
            )
        with (
            local.threadpool_limits(limits=1, user_api="blas")
            if local.threadpool_limits
            else nullcontext()
        ):
            scene = local._scene_inputs(sh["SCI"].data, pre, sh["ERR"].data)
            shortages = _local_shortages(scene, zip(prior_rows["x"], prior_rows["y"]))
            banks, reference_inventory = [], []
            for ref_science, ref_residual in references:
                info = {"science": str(ref_science.resolve()), "donors": 0}
                reference_inventory.append(info)
                if not shortages:
                    info["status"] = "no local shortages"
                    continue
                try:
                    bank = read_reference(ref_science, ref_residual, geometry)
                except IncompatibleSamplingError:
                    info["status"] = "incompatible plate scale or orientation"
                    continue
                if bank is None:
                    info["status"] = "no calibration stars"
                    continue
                banks.append(bank)
                info["status"] = "read"
                info["donors"] = len(bank.models)
            new, added, trials = _from_scene(
                scene, shortages, sh["ERR"].data, geometry, banks
            )
            target_count = len(scene[4]) if scene is not None else 0
    rows = vstack([prior_rows, new])
    patches = np.concatenate([prior_patches, added])
    incremental_rows, incremental = (new, added) if already_local else (rows, patches)
    rows["other_pointing"] = np.arange(len(rows)) >= len(prior_rows)
    audit_id = uuid4().hex
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=output_dir.parent, prefix=".f480m-library-"
    ) as td:
        temporary = Path(td)
        changed = np.any(incremental != 0, axis=(1, 2))
        publish = bool(np.any(changed)) or not omit_unchanged
        trials.write(temporary / "reference_trials.ecsv", format="ascii.ecsv")
        for source, sign in ((residual_path, -1), (model_path, 1)) if publish else ():
            path = temporary / source.name
            _private_copy(source, path)
            with fits.open(path, mode="update") as hd:
                local.add_to_render(
                    hd["SCI"].data, incremental_rows, incremental, sign=sign
                )
                hdr = hd[0].header
                hdr["ADAPTF48"] = True
                hdr["ADAPTERM"] = True
                hdr["REFLIB48"] = (
                    True,
                    "Terminal PSF library from independent pointings",
                )
                hdr["NADAPF48"] = len(rows)
                hdr["ADAPID"] = audit_id
                for hdu in (hd[0], hd["SCI"]):
                    if "CHECKSUM" in hdu.header or "DATASUM" in hdu.header:
                        hdu.add_checksum()
        if publish:
            header = fits.PrimaryHDU()
            header.header["ADAPID"] = audit_id
            fits.HDUList(
                [
                    header,
                    fits.BinTableHDU(rows, name="STARS"),
                    fits.ImageHDU(patches, name="MODEL_ADD"),
                    fits.BinTableHDU(trials, name="REFERENCE_TRIALS"),
                ]
            ).writeto(temporary / (residual_path.stem + "_adaptive_stars.fits"))
        provenance = {
            "target": [
                str(p.resolve()) for p in (science_path, residual_path, model_path)
            ],
            "references": [[str(s.resolve()), str(r.resolve())] for s, r in references],
            "bright_targets": target_count,
            "local_stars": len(prior_rows),
            "matched_peer_trials": int(
                np.count_nonzero(trials["external_peers"] >= _MINIMUM_PEERS)
            ),
            "incremental_nonzero": int(np.count_nonzero(changed)),
            "published_mosaics": publish,
            "reference_scans": len(references) if shortages else 0,
            "reference_inventory": reference_inventory,
            "external_stars": len(new),
            "attempted": len(trials),
        }
        (temporary / "reference_library.json").write_text(
            json.dumps(provenance, indent=2) + "\n"
        )
        os.rename(temporary, output_dir)
    return provenance
