"""Match six o135 NRCB4 exposures and extract calibrated data and group differences.

Invoked by the detector trial CLI in run.py.
Four BRIGHT2 groups and two integrations are used. Diagnostic group slopes use
superbias, CRDS per-pixel linearity and flat correction; local background removes
pedestal/read offsets. Dark current, full-frame 1/f corrections and a full JWST
ramp fit are not reproduced. Stars are sampled by peak signal independently of
subtraction residuals. Fixed deterministic seeds make the sample reproducible.
"""

import warnings
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from astropy.io import fits
from astropy.wcs import WCS, FITSFixedWarning

warnings.simplefilter("ignore", FITSFixedWarning)
from config import HERE, FILTER as filt, MOSAIC as mosaic
from align import register, X as SX, Y as SY

CACHE = HERE / "cache"
Y, X = np.mgrid[-9:10, -9:10]
R = np.hypot(Y, X)
cal = sorted(CACHE.glob("*_cal.fits"))

with fits.open(mosaic) as h:
    mw = WCS(h["SCI"].header)
    tx, ty = np.rint(mw.world_to_pixel_values(266.84398179, -28.33332893)).astype(int)
    mosaic_cut = h["SCI"].data[ty + SY, tx + SX]
    worlds = mw.pixel_to_world_values(tx + SX, ty + SY)
    wrld = mw.pixel_to_world_values(tx, ty)
wc = []
delta = []
for f in cal:
    with fits.open(f) as h:
        w = WCS(h["SCI"].header).celestial
        px, py = np.rint(w.world_to_pixel_values(*wrld)).astype(int)
        sl = np.s_[py - 82 : py + 83, px - 82 : min(2048, px + 83)]
        _, corr, score = register(
            h["SCI"].data[sl].astype(float), w.slice(sl), worlds, mosaic_cut
        )
        wc.append(w)
        delta.append(corr)
        print(f.name, corr, score, flush=True)
with fits.open(cal[0], memmap=False) as h:
    img = h["SCI"].data
    img[~np.isfinite(img)] = -1e20
    img[(h["DQ"].data & 1) != 0] = -1e20
    er = h["ERR"].data
    maxima = ndimage.maximum_filter(img, 5) == img
    peak_floor = 60 if filt == "F480M" else 1000
    py, px = np.nonzero(maxima & (img >= peak_floor) & (img / np.maximum(er, 0.1) > 40))
    xy = np.stack([px, py], axis=-1)
    tree = cKDTree(xy)
    keep = []
    for i, (x, y) in enumerate(xy):
        if min(x, 2047 - x, y, 2047 - y) < 14:
            continue
        p = img[y, x]
        near = tree.query_ball_point((x, y), 9)
        if any(j != i and img[py[j], px[j]] > 0.18 * p for j in near):
            continue
        keep.append(i)
    src = xy[keep]
    peaks = img[src[:, 1], src[:, 0]]


def positions(src):
    sky = wc[0].pixel_to_world_values(src[:, 0] - delta[0][0], src[:, 1] - delta[0][1])
    pred = np.array(
        [np.array(w.world_to_pixel_values(*sky)).T + b for w, b in zip(wc, delta)]
    )
    covered = np.all((pred > 14) & (pred < 2033), axis=2).sum(axis=0)
    return sky, pred, covered


sky, pred, coverage = positions(src)
bins = (
    [150, 300, 600, 900, 1300, 2500]
    if filt == "F480M"
    else [3000, 7000, 12000, 20000, 30000]
)
groups = np.digitize(peaks, bins)
rng = np.random.default_rng(681351)
sel = []
for b in np.unique(groups):
    candidates = np.where((groups == b) & (coverage >= 4))[0]
    sel.extend(rng.choice(candidates, min(80, len(candidates)), replace=False))
tgt = np.array(wc[0].world_to_pixel_values(*wrld)) + delta[0]
ii = np.argmin(np.sum((src - tgt) ** 2, axis=1))
if np.hypot(*(src[ii] - tgt)) > 2:
    src = np.concatenate((src, [np.rint(tgt).astype(int)]))
    ii = len(src) - 1
sel = np.array([ii] + [j for j in sel if j != ii])
src = src[sel]
sky, pred, _ = positions(src)
result = []
readref = lambda pat, ext: fits.getdata(next(CACHE.glob(pat)), ext)
lin = readref("*linearity*", "COEFFS")
linbad = readref("*linearity*", "DQ")
bias = readref("*superbias*", "SCI")
flat = readref("*flat*", "SCI")
sat = readref("*saturation*", "SCI")
for di, f in enumerate(cal):
    with (
        fits.open(f, memmap=False) as h,
        fits.open(str(f).replace("_cal", "_uncal"), memmap=False) as u,
    ):
        data = h["SCI"].data
        err = h["ERR"].data
        dq = h["DQ"].data
        shot = np.sqrt(h["VAR_POISSON"].data + h["VAR_RNOISE"].data)
        raw = u["SCI"].data
        conv = h["SCI"].header["PHOTMJSR"] / h[0].header["TGROUP"]
        for j, (px, py) in enumerate(pred[di]):
            if np.min([px, py, 2047 - px, 2047 - py]) < 14:
                continue
            ix, iy = np.rint([px, py]).astype(int)
            s = data[iy - 2 : iy + 3, ix - 2 : ix + 3]
            if not np.isfinite(s).any():
                continue
            ky, kx = np.unravel_index(np.nanargmax(s), s.shape)
            x, y = ix + kx - 2, iy + ky - 2
            if np.hypot(x - px, y - py) > 2:
                continue
            sy, sx = y + Y, x + X
            dd = data[sy, sx]
            ee = err[sy, sx]
            dqcut = dq[sy, sx]
            if np.isfinite(dd[R <= 2]).sum() < 9:
                continue
            g = raw[:, :, sy, sx].astype(float)
            threshold = sat[sy, sx]
            # Keep the maximum raw fraction as well as the number of pixels
            # that reached their per-pixel saturation threshold in either ramp.
            rawfrac = float(np.max((g[:, -1] / threshold)[:, R <= 2]))
            clipped = np.any(g >= threshold[None, None], axis=(0, 1))
            coeff = lin[:, sy, sx]
            inp = g - bias[sy, sx]
            linear = np.zeros_like(inp)
            for c in coeff[::-1]:
                linear = linear * inp + c
            invalid = (
                (linbad[sy, sx] != 0)
                | (~np.isfinite(coeff).all(axis=0))
                | (coeff[1] == 0)
            )
            linear[:, :, invalid] = np.nan
            steps = np.diff(linear, axis=1) / flat[sy, sx] * conv
            # For each interval retain both endpoints below the threshold with a 5% margin.
            steps[g[:, 1:] >= threshold[None, None] * 0.95] = np.nan
            result.append(
                (
                    j,
                    di,
                    x,
                    y,
                    rawfrac,
                    clipped[R <= 2].sum(),
                    np.max(g[:, -1, :, :][:, R <= 2]),
                    dd.copy(),
                    ee.copy(),
                    shot[sy, sx],
                    dqcut.copy(),
                    steps.astype("f4"),
                )
            )
    print("dither", di + 1, len(result), "cumulative usable stamps", flush=True)
cols = list(zip(*result))
kw = dict(
    zip(
        (
            "star",
            "dither",
            "x",
            "y",
            "raw_fraction",
            "core_clipped",
            "raw_max",
            "data",
            "err",
            "shot",
            "dq",
            "steps",
        ),
        map(np.array, cols),
    )
)
mx, my = mw.world_to_pixel_values(*sky)
np.savez_compressed(
    HERE / "stamps.npz",
    **kw,
    mosaic_x=mx,
    mosaic_y=my,
    src=src,
    astrometric_offset=delta,
)
print(
    "archive",
    len(src),
    "stars",
    len(result),
    "stamps",
    "target native",
    src[0],
    flush=True,
)
