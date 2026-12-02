"""Fetch the 36 public, full-frame CAL products used for the B2/B-long dither trials."""

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from astropy.io import fits


def verify(path, detector, obs, exposure):
    primary = fits.getheader(path)
    expected = {
        "PROGRAM": "10678",
        "DETECTOR": detector.upper(),
        "OBSERVTN": obs,
        "EXPOSURE": str(exposure),
    }
    for key, value in expected.items():
        if primary[key] != value:
            raise ValueError(
                f"{path} metadata {key} is {primary[key]!r}, expected {value!r}"
            )
    with fits.open(path) as h:
        for key in ("SCI", "ERR", "DQ"):
            if h[key].shape != (2048, 2048):
                raise ValueError(f"{path}: missing full-frame {key}")
        if (
            path.stat().st_size
            < h[-1].fileinfo()["datLoc"] + h[-1].fileinfo()["datSpan"]
        ):
            raise ValueError(f"{path}: truncated FITS")
    digest = sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def get(item):
    directory, obs, det, exp = item
    visit = f"jw10678{obs}001"
    name = f"{visit}_02101_{exp:05}_{det}_cal.fits"
    url = f"https://stpubdata.s3.amazonaws.com/jwst/public/jw10678/{visit}/{name}"
    path = directory / name
    if path.is_file():
        digest = verify(path, det, obs, exp)
    else:
        with NamedTemporaryFile(dir=directory, suffix=".part", delete=False) as tmp:
            part = Path(tmp.name)
            try:
                with urlopen(url, timeout=120) as r:
                    for b in iter(lambda: r.read(1024 * 1024), b""):
                        tmp.write(b)
                tmp.flush()
                digest = verify(part, det, obs, exp)
                part.replace(path)
            finally:
                part.unlink(missing_ok=True)
    return {"name": name, "url": url, "bytes": path.stat().st_size, "sha256": digest}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    a.directory.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(a.workers) as pool:
        rows = list(
            pool.map(
                get,
                [
                    (a.directory, o, d, e)
                    for o in ("068", "118", "135")
                    for d in ("nrcb2", "nrcblong")
                    for e in range(1, 7)
                ],
            )
        )
    with (a.directory / "dither_manifest.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
