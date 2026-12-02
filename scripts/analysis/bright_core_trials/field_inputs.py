"""Inventory the exposure membership of the released PSF comparison fields.

In --stage mode, expose just these members to a fresh pair of production
cataloging runs. Read-only and writable product types follow the reduction
repository's stage_scratch_basepath.sh conventions. No prior extraction
catalog, starless image or background is an input.
"""

import argparse
import csv
import re
import shutil
import tempfile
from pathlib import Path

from astropy.io import fits

BANDS = {
    "F212N": {f"nrc{m}{n}" for m in "ab" for n in range(1, 5)},
    "F480M": {f"nrc{m}long" for m in "ab"},
}
OBSERVATIONS = ("068", "118", "135")


def inventory(mosaics, caches):
    seen = {}
    for cache in caches:
        for file in cache.glob("jw*_cal.fits"):
            if file.is_file():
                seen.setdefault(file.name, file.resolve())
    rows = []
    for obs in OBSERVATIONS:
        for band, detectors in BANDS.items():
            name = f"jw10678-o{obs}_t001_nircam_clear-{band.lower()}-merged_i2d.fits"
            path = mosaics / name
            if not path.is_file():
                path = mosaics / band / "pipeline" / name
            with fits.open(path) as hdus:
                if (
                    hdus[0].header["FILTER"] != band
                    or hdus[0].header["OBSERVTN"] != obs
                ):
                    raise ValueError(f"Unexpected observation or filter in {name}")
                members = sorted(hdus["HDRTAB"].data["FILENAME"])
                ny, nx = hdus["SCI"].shape
            used = set()
            for member in members:
                match = re.fullmatch(
                    rf"(jw10678{obs}001_\d+_(\d+)_(nrc\w+))_destreak.fits",
                    member.strip(),
                )
                if not match:
                    raise ValueError(f"Unexpected HDRTAB member {member}")
                stem, exposure, detector = match.groups()
                used.add((int(exposure), detector))
                cal = f"{stem}_cal.fits"
                rows.append(
                    {
                        "obs": obs,
                        "band": band,
                        "mosaic": name,
                        "nx": nx,
                        "ny": ny,
                        "exposure": int(exposure),
                        "detector": detector,
                        "hdrtab": member,
                        "crf": f"{stem}_destreak_o{obs}_crf.fits",
                        "public_crf": f"{stem}_o{obs}_crf.fits",
                        "ramp": f"{stem}_ramp.fits",
                        "cal": cal,
                        "mast": f"https://stpubdata.s3.amazonaws.com/jwst/public/jw10678/{stem.split('_')[0]}/{cal}",
                        "local_cal": str(seen.get(cal, "")),
                    }
                )
            expected = {(i, d) for i in range(1, 7) for d in detectors}
            if used != expected or len(members) != len(expected):
                raise ValueError(f"{name} has unexpected members: {used ^ expected}")
    return rows


def stage(rows, released, scratch, obs):
    """Scope all products, offsets, references and m2 seeds to one observation."""
    scratch = scratch.resolve()
    released = released.resolve()
    if (
        scratch == released
        or released in scratch.parents
        or scratch in released.parents
    ):
        raise ValueError("Production and experiment directories must be independent.")
    destination = scratch / f"o{obs}"
    if destination.exists():
        raise FileExistsError(f"Experiment already staged at {destination}")
    inputs = {}
    for row in rows:
        if row["obs"] != obs:
            continue
        band = row["band"]
        pipe = Path(band, "pipeline")
        for key in ("crf", "mosaic"):
            item = pipe / row[key]
            if not (released / item).is_file():
                raise FileNotFoundError(released / item)
            inputs[item] = "link" if key == "crf" else "copy"
        for key in ("cal", "ramp"):
            item = pipe / row[key]
            if (released / item).is_file():
                inputs[item] = "link"
    for directory, globs, mode in [
        ("catalogs", [f"gaia_virac2_refcat*_o{obs}.fits"], "copy"),
        ("offsets", ["*.csv"], "copy"),
        ("psfs", ["*.fits"], "link"),
    ]:
        for glob in globs:
            paths = sorted((released / directory).glob(glob))
            if directory == "catalogs" and len(paths) != 1:
                raise ValueError(
                    f"Expected one released reference catalog matching {glob}, found {len(paths)}"
                )
            for path in paths:
                inputs[path.relative_to(released)] = mode
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as tmpdir:
        temporary = Path(tmpdir, f"o{obs}")
        for arm in ("baseline", "fixed"):
            base = temporary / arm / released.name
            for item, mode in inputs.items():
                target = base / item
                target.parent.mkdir(parents=True, exist_ok=True)
                if mode == "link":
                    target.symlink_to(released / item)
                else:
                    shutil.copy2(released / item, target)
            for name in ("regions_", "reduction"):
                if (released / name).is_dir():
                    (base / name).symlink_to(released / name, target_is_directory=True)
        temporary.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mosaics", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--cal-cache", type=Path, action="append", default=[])
    parser.add_argument("--stage", choices=OBSERVATIONS)
    parser.add_argument("--released-base", type=Path)
    parser.add_argument("--scratch", type=Path)
    args = parser.parse_args()
    if args.stage and not (args.released_base and args.scratch):
        parser.error("--stage requires --released-base and --scratch")
    rows = inventory(args.mosaics, args.cal_cache)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for obs in OBSERVATIONS:
        for band in BANDS:
            group = [r for r in rows if r["obs"] == obs and r["band"] == band]
            print(
                f"o{obs} {band}  {len(group)} frames, {sum(bool(r['local_cal']) for r in group)} public CAL cached"
            )
    if args.stage:
        stage(rows, args.released_base, args.scratch, args.stage)


if __name__ == "__main__":
    main()
