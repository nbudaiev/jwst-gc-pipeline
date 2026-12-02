"""Native PSF reconstruction on six o135 dithers of program 10678."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import re
from astropy.io import fits
from urllib.request import Request, urlopen
from concurrent.futures import ThreadPoolExecutor

BASE = "https://stpubdata.s3.amazonaws.com/jwst/public/jw10678/jw10678135001"
CRDS = "https://jwst-crds.stsci.edu/unchecked_get/references/jwst"
EPSF = "https://raw.githubusercontent.com/JWST-GC/epsfs/7a09209bc0008e39c31577b855fbab1ac6d151c6"
ROOT = Path(__file__).resolve().parent


RATE_PREFIX = 33_800_000


def validate_file(path, name, ranged):
    """A complete product must include its final HDU data block."""
    size = path.stat().st_size
    with fits.open(path, memmap=True, lazy_load_hdus=True) as hd:
        if ranged:
            if (
                size != RATE_PREFIX
                or hd[1].name != "SCI"
                or hd[1].shape != (2, 2048, 2048)
            ):
                raise IOError(f"Invalid RATEINTS SCI prefix for {name}")
            layout = hd[1].fileinfo()
        else:
            if size % 2880:
                raise IOError(f"Truncated FITS block in {name}")
            if name.endswith(("_uncal.fits", "_cal.fits")) and "ASDF" not in hd:
                raise IOError(f"Missing final ASDF extension in {name}")
            if name.startswith("epsf_") and ("NODE_X" not in hd or "NODE_Y" not in hd):
                raise IOError(f"Missing empirical PSF lattice in {name}")
            if name.startswith("jwst_") and "DQ" not in hd:
                raise IOError(f"Missing CRDS data-quality plane in {name}")
            hd.verify("exception")
            layout = hd[-1].fileinfo()
        if layout["datLoc"] + layout["datSpan"] > size:
            raise IOError(f"Incomplete FITS data plane in {name}")


def install_epsf(args):
    name = (
        "epsf_core_nrcb4_f212n.fits"
        if args.filter == "F212N"
        else "epsf_core_nrcb5_f480m.fits"
    )
    dest = args.work_dir / "cache" / name
    if args.epsf:
        validate_file(args.epsf, name, False)
        h = fits.getheader(args.epsf)
        if h["FILTER"] != args.filter or h["SRCDET"] != (
            "nrcb4" if args.filter == "F212N" else "nrcblong"
        ):
            raise ValueError("ePSF detector/filter mismatch")
        dest.parent.mkdir(parents=True, exist_ok=True)
        if args.epsf.resolve() != dest.resolve():
            tmp = dest.with_suffix(".part")
            shutil.copyfile(args.epsf, tmp)
            tmp.replace(dest)
    return name


def fetch(args):
    cache = args.work_dir / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    short = args.filter == "F212N"
    det = "nrcb4" if short else "nrcblong"
    jobs = []
    for d in range(1, 7):
        for kind in ("cal", "uncal", "rateints"):
            name = f"jw10678135001_02101_0000{d}_{det}_{kind}.fits"
            ranged = kind == "rateints"
            jobs.append(
                (
                    f"{BASE}/{name}",
                    cache / (name + ".prefix" if ranged else name),
                    ranged,
                )
            )
    refs = (
        ("linearity_0050", "saturation_0112", "superbias_0358", "flat_0710")
        if short
        else ("linearity_0049", "saturation_0115", "superbias_0354", "flat_0772")
    )
    for ref in refs:
        name = f"jwst_nircam_{ref}.fits"
        jobs.append((f"{CRDS}/{name}", cache / name, False))
    name = "epsf_core_nrcb4_f212n.fits" if short else "epsf_core_nrcb5_f480m.fits"
    jobs.append((f"{EPSF}/{name}", cache / name, False))

    def get(job):
        url, target, ranged = job
        if target.is_file():
            try:
                validate_file(target, target.name, ranged)
                return
            except (OSError, ValueError):
                pass
        tmp = target.with_suffix(target.suffix + ".part")
        for attempt in range(3):
            try:
                req = Request(
                    url,
                    headers={"Range": f"bytes=0-{RATE_PREFIX - 1}"} if ranged else {},
                )
                with urlopen(req, timeout=180) as response, tmp.open("wb") as output:
                    if ranged:
                        pattern = rf"bytes 0-{RATE_PREFIX - 1}/[0-9]+"
                        if (
                            response.status != 206
                            or re.fullmatch(
                                pattern, response.headers.get("Content-Range", "")
                            )
                            is None
                        ):
                            raise IOError("Invalid contiguous RATEINTS SCI range")
                    shutil.copyfileobj(response, output)
                    expect = int(response.headers["Content-Length"])
                if tmp.stat().st_size != expect:
                    raise IOError(f"Incomplete download {url}")
                validate_file(tmp, target.name, ranged)
                tmp.replace(target)
                return
            except (OSError, ValueError):
                if attempt == 2:
                    if target.name.startswith("epsf_"):
                        raise RuntimeError(
                            "Supply the pinned ePSF file via --epsf or prepopulate cache"
                        ) from None
                    raise
                time.sleep(attempt + 1)

    with ThreadPoolExecutor(max_workers=4) as workers:
        list(workers.map(get, jobs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--filter", choices=("F212N", "F480M"), required=True)
    parser.add_argument(
        "--science", required=True, type=Path, help="Released o135 SCI i2d FITS"
    )
    parser.add_argument(
        "--m7", required=True, type=Path, help="Released o135 m7 residual i2d FITS"
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        required=True,
        help="Independent cache/results directory per filter",
    )
    parser.add_argument(
        "--epsf", type=Path, help="Local pinned ePSF FITS, copied to the filter cache"
    )
    parser.add_argument(
        "--fetch",
        action="store_true",
        help="Fetch missing public detector FITS and CRDS/ePSF references",
    )
    parser.add_argument(
        "--raw-diagnostics",
        action="store_true",
        help="Also evaluate diagnostic group slopes and core masking",
    )
    parser.add_argument(
        "--from-step",
        choices=(
            "extract",
            "official",
            "shape_modes",
            "project",
            "inject_drizzle",
            "companions",
            "blend",
            "figures",
        ),
        default="extract",
    )
    args = parser.parse_args()
    if not args.science.is_file() or not args.m7.is_file():
        parser.error("science and m7 mosaic paths must exist")
    args.work_dir = args.work_dir.resolve()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    install_epsf(args)
    if args.fetch:
        fetch(args)
    env = dict(
        os.environ,
        PSF_TRIAL_DATA=str(args.work_dir),
        PSF_TRIAL_FILTER=args.filter,
        PSF_TRIAL_SCIENCE=str(args.science.resolve()),
        PSF_TRIAL_RESIDUAL=str(args.m7.resolve()),
    )
    stages = [
        "extract",
        "official",
        "shape_modes",
        "project",
        "inject_drizzle",
        "companions",
        "blend",
        "figures",
    ]
    if args.filter == "F480M":
        stages.append("blend_figure")
    for stage in stages[stages.index(args.from_step) :]:
        if stage == "shape_modes" and args.raw_diagnostics:
            for diagnostic in ("measure", "shape_modes", "project"):
                subprocess.run(
                    [sys.executable, str(ROOT / (diagnostic + ".py")), args.filter],
                    env=env,
                    check=True,
                )
        flags = ["official"] if stage in ("shape_modes", "project") else []
        subprocess.run(
            [sys.executable, str(ROOT / (stage + ".py")), args.filter, *flags],
            env=env,
            check=True,
        )


if __name__ == "__main__":
    main()
