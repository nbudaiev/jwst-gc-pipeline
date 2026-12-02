"""Fit and score locally calibrated bright-star scenes for program 10678."""

import argparse
import csv
import warnings
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import FITSFixedWarning
from scene_data import PATCHES, extract
from scene_model import (
    CORE,
    FOLDS,
    RING,
    XX,
    YY,
    ZONE,
    peer_features,
    predict,
    source_design,
)
from scipy import ndimage

warnings.filterwarnings("ignore", category=FITSFixedWarning)
PLANES = (
    "SCI",
    "M7",
    "SKY",
    "PRODUCT",
    "WITHHELD",
    "CENTER3",
    "GUARDED",
    "ADAPT_CV",
    "ADAPT_ALL",
)


def rms(a, region):
    return float(np.sqrt(np.mean(a[region] ** 2)))


def run(filt, dirs, coords, out):
    ims, labels, aux = extract(filt, dirs, coords)
    raw, models, res, errs, skies, blanks = ims.transpose(1, 0, 2, 3)
    fitlabels = labels.copy()
    fitlabels[:, 7] = models[:, 10, 10]
    features = peer_features(models, fitlabels)
    rows = []
    products = []
    fixedmask = np.ones_like(XX, dtype=bool)
    center = (abs(XX) <= 1) & (abs(YY) <= 1)
    guard = (abs(XX) <= 2) & (abs(YY) <= 2)
    for i in np.where(labels[:, -1])[0]:
        obs, patch, x, y, cx, cy, amp, science_peak, noise, _ = labels[i]
        peak = fitlabels[i, 7]
        ra, dec, bx, by = aux[i]
        distinct = (abs(x - labels[:, 2]) > 64) | (abs(y - labels[:, 3]) > 64)
        ref = np.where((labels[:, 0] == obs) & distinct)[0]
        # Independent reference field gives a different primary shape for injections.
        other = np.where(labels[:, 0] != obs)[0]
        dist = np.sum((features[other, 1:3] - features[i, 1:3]) ** 2, axis=1)
        ids = other[np.argsort(dist)[:30]]
        injection_psf = np.median(models[ids] / fitlabels[ids, 7, None, None], axis=0)

        design = source_design(filt, ref, res, models, features, i, fitlabels, errs[i])
        z = res[i] / peak
        full = predict(z, design, fixedmask)
        fulla = predict(z, design, fixedmask, adaptive=True)
        held = np.zeros_like(z)
        helda = held.copy()
        flat = source_design(
            filt,
            ref,
            res,
            models,
            features,
            i,
            fitlabels,
            np.full_like(errs[i], np.median(errs[i][ZONE])),
        )
        flat_pred = held.copy()
        null = held.copy()
        for k in range(4):
            test = FOLDS == k
            held[test] = predict(z, design, ~test)[test]
            helda[test] = predict(z, design, ~test, adaptive=True)[test]
            flat_pred[test] = predict(z, flat, ~test)[test]
            if np.isfinite(blanks[i]).all():
                null[test] = (
                    predict(blanks[i] / peak, design, ~test)
                    - predict(np.zeros_like(z), design, ~test)
                )[test]
        central = predict(z, design, ~center)
        guarded = predict(z, design, ~guard)
        row = {
            "filter": filt,
            "obs": int(obs),
            "patch": PATCHES[int(patch)],
            "x": int(x),
            "y": int(y),
            "ra": float(ra),
            "dec": float(dec),
            "peak": science_peak,
            "render_peak": peak,
            "sky": skies[i, 10, 10],
            "noise": noise,
            "blank_x": bx,
            "blank_y": by,
            "n_ref": len(ref),
            "sum_correction_over_core_flux": full.sum() * peak / amp,
        }
        original = res[i]
        for name, im in (
            ("m7", original),
            ("full", original - peak * full),
            ("cv", original - peak * held),
            ("adaptive", original - peak * helda),
            ("adaptive_full", original - peak * fulla),
            ("flat_err", original - peak * flat_pred),
        ):
            for band, zone in [("core", CORE), ("ring", RING)]:
                row[f"{name}_{band}"] = rms(im, zone)
                row[f"{name}_{band}_gain"] = 1 - rms(im, zone) / rms(original, zone)
            row[name + "_core_max"] = float(np.max(abs(im[CORE])))
        for name, pr in [
            ("center", central),
            ("guard", guarded),
            ("adaptive_center", predict(z, design, ~center, adaptive=True)),
            ("adaptive_guard", predict(z, design, ~guard, adaptive=True)),
        ]:
            row[name + "_rms"] = rms(original - peak * pr, center)
            row[name + "_gain"] = 1 - row[name + "_rms"] / rms(original, center)
        row["m7_center_rms"] = rms(original, center)
        row["blank_m7"] = rms(blanks[i], CORE)
        row["blank_after"] = rms(blanks[i] - peak * null, CORE)
        row["blank_gain"] = 1 - row["blank_after"] / max(row["blank_m7"], 1e-10)
        # Inject into SCI and released m7 with the input catalog held fixed.
        # Their difference, the rendered predictor (including its peak), is
        # exactly invariant. The fit response includes refitting every coefficient.
        rng = np.random.default_rng([10678, int(obs), int(x), int(y)])
        for sep in (2, 3, 5):
            angle = rng.uniform(0, 2 * np.pi)
            dx, dy = sep * np.cos(angle), sep * np.sin(angle)
            # Broaden the independent-field template to stress shape mismatch.
            ps = ndimage.shift(
                ndimage.gaussian_filter(injection_psf, 0.42),
                (dy, dx),
                order=3,
                mode="nearest",
            )
            inj = ps * (0.03 * amp / max(injection_psf[CORE].sum(), 1e-8))
            differential = (
                predict((original + inj) / peak, design, fixedmask) - full
            ) * peak
            ap = np.hypot(XX - dx - cx, YY - dy - cy) <= 2.5
            adaptive_response = (
                predict((original + inj) / peak, design, fixedmask, adaptive=True)
                - fulla
            ) * peak
            row[f"adaptive_throughput_{sep}px"] = np.sum(
                (inj - adaptive_response)[ap] * inj[ap]
            ) / np.sum(inj[ap] ** 2)
            row[f"throughput_{sep}px"] = np.sum(
                (inj - differential)[ap] * inj[ap]
            ) / np.sum(inj[ap] ** 2)
        # Broader tilted structure is a further control on diffuse-scene response.
        emission = (
            np.exp(
                -0.5
                * (
                    ((XX - 2) * 0.7 + (YY + 1) * 0.7) ** 2 / 9
                    + ((XX - 2) * 0.7 - (YY + 1) * 0.7) ** 2 / 1.4
                )
            )
            * 0.03
            * peak
        )
        reply = (predict((original + emission) / peak, design, fixedmask) - full) * peak
        row["throughput_extended"] = np.sum(
            (emission - reply)[CORE] * emission[CORE]
        ) / np.sum(emission[CORE] ** 2)
        adaptive_reply = (
            predict((original + emission) / peak, design, fixedmask, adaptive=True)
            - fulla
        ) * peak
        row["adaptive_throughput_extended"] = np.sum(
            (emission - adaptive_reply)[CORE] * emission[CORE]
        ) / np.sum(emission[CORE] ** 2)
        sky = skies[i]
        products.append(
            np.stack(
                (
                    raw[i],
                    original + sky,
                    sky,
                    original + sky - peak * full,
                    original + sky - peak * held,
                    original + sky - peak * central,
                    original + sky - peak * guarded,
                    original + sky - peak * helda,
                    original + sky - peak * fulla,
                )
            )
        )
        rows.append(row)
    with (out / (filt + "_scene.csv")).open("w", newline="") as h:
        w = csv.DictWriter(h, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    primary = fits.PrimaryHDU()
    primary.header["FILTER"] = filt
    primary.header["PROGRAM"] = 10678
    primary.header["PIXORIG"] = 0
    cubes = np.array(products, dtype="f4").transpose(1, 0, 2, 3)
    hdus = [primary, fits.BinTableHDU(Table(rows=rows), name="TARGETS")]
    for name, plane in zip(PLANES, cubes):
        h = fits.ImageHDU(plane, name=name)
        h.header["BUNIT"] = "MJy/sr"
        hdus.append(h)
    fits.HDUList(hdus).writeto(
        out / (filt + "_scenes.fits"), overwrite=True, checksum=True
    )
    print(f"Wrote {len(rows)} {filt} stars", flush=True)


if __name__ == "__main__":
    pa = argparse.ArgumentParser(description=__doc__)
    pa.add_argument("--data-dir", type=Path, nargs="+", required=True)
    pa.add_argument(
        "--positions",
        type=Path,
        default=None,
    )
    pa.add_argument("--output", type=Path, required=True)
    pa.add_argument(
        "--filter", nargs="+", choices=["F212N", "F480M"], default=["F212N", "F480M"]
    )
    args = pa.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for filt in args.filter:
        run(filt, args.data_dir, args.positions, args.output)
