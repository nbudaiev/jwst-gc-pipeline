"""Run both filters through the production source-extraction phases in one arm.

Requires the full contributor set for program 10678. The input base must be a
scratch tree without prior extraction products from another arm. Read-only
input copies or links may be shared between baseline and fixed trees.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from field_inputs import BANDS, OBSERVATIONS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("obs", choices=OBSERVATIONS)
    parser.add_argument("arm", choices=["baseline", "fixed", "revised", "candidate"])
    parser.add_argument("base", type=Path)
    parser.add_argument("cores", type=Path)
    parser.add_argument("--public-crfs", action="store_true")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument(
        "--band", choices=["F212N", "F480M"], help="Run a single-band work unit"
    )
    execution = parser.add_mutually_exclusive_group()
    execution.add_argument("--per-frame-only", action="store_true")
    execution.add_argument("--finalize-only", action="store_true")
    parser.add_argument("--skip-if-done", action="store_true")
    parser.add_argument("--start-phase", choices=["m3", "m4", "m5", "m6", "m7"])
    parser.add_argument("--stop-after", choices=["m12", "m3", "m4", "m5", "m6", "m7"])
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    obs = args.obs
    suffix = f"o{obs}_crf" if args.public_crfs else f"destreak_o{obs}_crf"
    base = args.base.absolute()
    cores = args.cores.resolve()
    for band, detectors in BANDS.items():
        if args.band and band != args.band:
            continue
        folder = base / band / "pipeline"
        expected = {
            f"jw10678{obs}001_02101_{n:05d}_{det}_{suffix}.fits"
            for n in range(1, 7)
            for det in detectors
        }
        found = {
            p.name for p in folder.glob(f"jw10678{obs}*_{suffix}.fits") if p.is_file()
        }
        if expected != found:
            parser.error(
                f"{folder} has {len(found)} frames; differing members {sorted(expected ^ found)}"
            )
        for detector in detectors:
            core = (
                cores / f"epsf_core_{detector.replace('long', '5')}_{band.lower()}.fits"
            )
            if not core.is_file():
                parser.error(f"Missing empirical core {core}")
    cmd = [
        sys.executable,
        "-u",
        "-m",
        "jwst_gc_pipeline.photometry.crowdsource_catalogs_long",
        "--proposal_id=10678",
        "--target=gc-treasury",
        f"--field={obs}",
        "--each-exposure",
        f"--filternames={args.band or 'F212N,F480M'}",
        "--modules=merged",
        f"--each-suffix={suffix}",
        "--max-group-size=10",
        f"--parallel-workers={args.workers}",
        "--daophot",
        "--skip-crowdsource",
    ]
    if args.arm == "fixed":
        cmd.extend(
            [f"--protected-f212n-grid-dir={cores}", "--adaptive-f480m-residuals"]
        )
    if args.arm in {"revised", "candidate"}:
        cmd.extend(
            [
                f"--protected-f212n-grid-dir={cores}",
                "--protected-f212n-annulus",
                "--terminal-f480m-cores",
            ]
        )
    if args.arm == "candidate":
        cmd.append("--protected-f212n-reference-seeds")
    if args.per_frame_only:
        cmd.append("--manual-skip-finalize")
    if args.finalize_only:
        cmd.append("--manual-finalize-only")
    if args.skip_if_done:
        cmd.append("--skip-if-done")
    if args.stop_after:
        cmd.append(f"--manual-stop-after-phase={args.stop_after}")
    if args.start_phase:
        cmd.append(f"--manual-start-phase={args.start_phase}")
    env = dict(
        os.environ,
        GC_BASEPATH_OVERRIDE=str(base),
        PSF_EPSF_CORE_DIR=str(cores),
        SATSTAR_SEED_REQUIRE_SAT_DQ_FILTERS="F212N",
        GC_ALLOW_DEV="1",
    )
    print(f"{args.arm} | {base} | {cmd}", flush=True)
    subprocess.run(cmd, env=env, check=True)


if __name__ == "__main__":
    main()
