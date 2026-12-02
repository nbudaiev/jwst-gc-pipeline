"""Flat-field official RATEINTS SCI cutouts and measure agreement with CAL SCI."""

import csv
import numpy as np
from astropy.io import fits
from measure import HERE, X, Y

cache = HERE / "cache"
z = np.load(HERE / "stamps.npz")
di = z["dither"]
x = z["x"]
y = z["y"]
measured = z["data"]
flat = fits.getdata(next(cache.glob("*flat_*.fits")), "SCI")
arr = np.empty((len(x), 2, 19, 19), dtype="f4")
for j, p in enumerate(sorted(cache.glob("*_rateints.fits.prefix"))):
    hcal = fits.getheader(str(p).replace("_rateints.fits.prefix", "_cal.fits"), 1)
    # This HTTP range includes the primary header and the entire SCI HDU.
    # Do not enumerate later HDUs; those are intentionally not downloaded.
    with fits.open(p, memmap=True, lazy_load_hdus=True) as h:
        sci = h[1]
        assert sci.name == "SCI" and sci.shape == (2, 2048, 2048)
        for n in np.flatnonzero(di == j):
            xx, yy = x[n] + X, y[n] + Y
            arr[n] = sci.data[:, yy, xx] * hcal["PHOTMJSR"] / flat[yy, xx]
out = HERE / "official_integrations.npz"
np.savez_compressed(out, science=arr)
with (HERE / "official_check.csv").open("w", newline="") as fp:
    wr = csv.writer(fp)
    wr.writerow(
        [
            "star",
            "dither",
            "cal_peak",
            "mean_integrations_peak",
            "fraction",
            "raw_fraction",
        ]
    )
    for j, (a, im) in enumerate(zip(arr, measured)):
        rate = np.nanmean(a[:, 9, 9])
        wr.writerow(
            [
                z["star"][j],
                di[j] + 1,
                im[9, 9],
                rate,
                rate / im[9, 9],
                z["raw_fraction"][j],
            ]
        )
