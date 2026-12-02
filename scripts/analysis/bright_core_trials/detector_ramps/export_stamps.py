"""Export the same-science and two-source detector results as aligned FITS stamps."""

import argparse
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS


def export(work, m7, out):
    cat = Table.read(work / "official_m7_projection.csv", format="ascii.csv")
    with np.load(work / "official_m7_projection.npz") as fit, fits.open(m7) as original:
        if not np.array_equal(cat["star"], fit["star"]):
            raise ValueError("Star ID order mismatch")
        x, y = np.asarray(cat["x"]).astype(int), np.asarray(cat["y"]).astype(int)
        ra, dec = WCS(original["SCI"].header).celestial.pixel_to_world_values(x, y)
        cat["ra_deg"] = ra
        cat["dec_deg"] = dec
        exact = np.stack(
            [
                original["SCI"].data[j - 10 : j + 11, i - 10 : i + 11]
                for i, j in zip(x, y, strict=True)
            ]
        )
        sky = exact - fit["m7"]
        primary = fits.PrimaryHDU()
        primary.header["PIXORIG"] = 0
        primary.header["OBSNUM"] = "135"
        hd = [primary, fits.BinTableHDU(cat, name="TARGETS")]
        planes = {
            "SCI": fit["science"],
            "M7": exact,
            "SKY": sky,
            "FIXED": fit["same_fixed"] + sky,
            "CALIBRATED": fit["same_sci"] + sky,
            "INTHOLD": fit["hold_field"] + sky,
            "NOISE": fit["noise"],
            "CLOSURE": fit["closure"],
        }
        file = work / "companion_scene.npz"
        if file.exists():
            two = np.full(exact.shape, np.nan, dtype="f4")
            with np.load(file) as z:
                lookup = {int(s): i for i, s in enumerate(cat["star"])}
                for k, im in zip(z["star"], z["residual"], strict=True):
                    i = lookup[int(k)]
                    two[i] = im + sky[i]
            planes["TWOSOURCE"] = two
        for name, image in planes.items():
            h = fits.ImageHDU(image.astype("f4"), name=name)
            h.header["BUNIT"] = "MJy/sr"
            hd.append(h)
        primary.header["COMMENT"] = (
            "Residual planes use the common released m7 local sky pedestal."
        )
        fits.HDUList(hd).writeto(out, overwrite=True, checksum=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("work", "m7", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    a = p.parse_args()
    export(a.work, a.m7, a.out)
