"""Forward-inject a faint neighbor in all native exposures and measure its drizzled flux."""

import numpy as np
from scipy import ndimage


def throughput(
    visits,
    wcs,
    mosaic_wcs,
    mx,
    my,
    exptimes,
    idx,
    masks,
    bank,
    coefficients,
    refs,
    fraction,
    filt,
    seed,
    pixfrac,
):
    # Local import also allows running scene_native.py as a command-line script.
    from scene_data import sky_plane
    from scene_model import CORE, RING, XX, YY
    from scene_native import (
        NATIVE_X,
        NATIVE_Y,
        drizzle,
        features,
        fit_native,
        render,
        shape_basis,
    )
    from scene_native_protected import fit as protect

    rng = np.random.default_rng(seed)
    ax, ay = np.median([[t["skyx"], t["skyy"]] for t in visits], axis=0)
    vals = {}
    initial_images = [np.full((21, 21), np.nan), np.full((21, 21), np.nan)]

    def protected(p):
        if "protected_fit" in p:
            return
        f = protect(p["sci"], p["sigma"], p["good"], p["spline"], p["opt"])
        p["protected_fit"] = f
        q = {"x": p["x"], "y": p["y"], "peak": f["peak"], "cx": f["x"], "cy": f["y"]}
        near = refs[np.argsort(np.sum((bank[refs] - features(q)) ** 2, axis=1))[:30]]
        p["protected_star"] = f["star"] + f["peak"] * (
            shape_basis(f["x"], f["y"]) @ np.median(coefficients[near], axis=0)
        )
        x, y = wcs[p["di"]].pixel_to_world_values(p["x"] + f["x"], p["y"] + f["y"])
        p["protected_center"] = mosaic_wcs.world_to_pixel_values(x, y)

    for t in visits:
        protected(t)
    for sep in (2, 5):
        angle = rng.uniform(0, 2 * np.pi)
        dx, dy = sep * np.cos(angle), sep * np.sin(angle)
        w1 = mosaic_wcs.pixel_to_world_values(ax + dx, ay + dy)
        w0 = mosaic_wcs.pixel_to_world_values(ax, ay)
        altered = []
        injected = []
        for t in visits:
            di = t["di"]
            w = wcs[di]
            spline = t["spline"]
            base = t["opt"]
            px, py = w.world_to_pixel_values(*w1)
            qx, qy = w.world_to_pixel_values(*w0)
            signal = render(
                spline,
                base["x"] + px - qx,
                base["y"] + py - qy,
                fraction * base["flux"],
            )
            signal = ndimage.gaussian_filter(signal, 0.35)
            after = fit_native(
                t["sci"] + signal,
                t["sigma"],
                t["good"],
                spline,
                0,
                2 if filt == "F212N" else 0.05,
            )
            if after is None:
                break
            alt = t.copy()
            alt.pop("protected_star", None)
            alt.pop("protected_fit", None)
            alt["sci"] = t["sci"] + signal
            alt["opt"] = after
            alt["cx"] = after["x"]
            alt["cy"] = after["y"]
            alt["peak"] = after["peak"]
            wx, wy = w.pixel_to_world_values(t["x"] + alt["cx"], t["y"] + alt["cy"])
            xx, yy = mosaic_wcs.world_to_pixel_values(wx, wy)
            alt["skyx"] = float(xx)
            alt["skyy"] = float(yy)
            injected.append(signal)
            protected(alt)
            altered.append(alt)
        if len(altered) != len(visits):
            for key in (
                "fixed",
                "field",
                "flex",
                "held_shape",
                "protected",
                "m7_delta",
                "protected_held",
            ):
                vals[f"{key}_throughput_{sep}px"] = np.nan
            continue
        sums = np.zeros((10, 21, 21))
        den = np.zeros((21, 21))
        for n, t in enumerate(visits):
            di = t["di"]
            w = wcs[di]
            spline = t["spline"]

            def models(seq, di=di, n=n, spline=spline, w=w):
                v = seq[n]
                a = v["opt"]
                near = refs[
                    np.argsort(np.sum((bank[refs] - features(v)) ** 2, axis=1))[:30]
                ]
                field = a["star"] + a["peak"] * (
                    a["basis"] @ np.median(coefficients[near], axis=0)
                )
                flex = a["star"] + a["peak"] * (a["basis"] @ a["coeff"])
                other = [r for r in seq if r["di"] != di]
                ux, uy = np.median([[r["skyx"], r["skyy"]] for r in other], axis=0)
                hx, hy = w.world_to_pixel_values(
                    *mosaic_wcs.pixel_to_world_values(ux, uy)
                )
                cx, cy = hx - v["x"], hy - v["y"]
                flux = np.median([r["opt"]["flux"] for r in other])
                shape = np.median([r["opt"]["coeff"] for r in other], axis=0)
                prior = render(spline, cx, cy, flux) + flux * spline.ev(0, 0) * (
                    shape_basis(cx, cy) @ shape
                )
                ox, oy = np.median([r["protected_center"] for r in other], axis=0)
                hx, hy = w.world_to_pixel_values(
                    *mosaic_wcs.pixel_to_world_values(ox, oy)
                )
                cx, cy = hx - v["x"], hy - v["y"]
                flux = np.median([r["protected_fit"]["flux"] for r in other])
                peak = flux * spline.ev(0, 0)
                query = {"x": v["x"], "y": v["y"], "cx": cx, "cy": cy, "peak": peak}
                near = refs[
                    np.argsort(np.sum((bank[refs] - features(query)) ** 2, axis=1))[:30]
                ]
                hold = render(spline, cx, cy, flux) + peak * (
                    shape_basis(cx, cy) @ np.median(coefficients[near], axis=0)
                )
                return [
                    a["star"],
                    field,
                    flex,
                    prior,
                    v["protected_star"],
                    field - a["star"],
                    hold,
                ]

            before = models(visits)
            after = models(altered)
            signal = injected[n]
            rx, ry = w.pixel_to_world_values(t["x"] + NATIVE_X, t["y"] + NATIVE_Y)
            ox, oy = mosaic_wcs.world_to_pixel_values(rx, ry)
            pixmap = np.stack((ox - mx + 10, oy - my + 10), axis=-1)
            for k, plane in enumerate(
                [
                    signal,
                    *[signal - (q - p) for p, q in zip(before, after, strict=True)],
                    t["sci"] - before[4],
                    t["sci"] - before[6],
                ]
            ):
                img, weight = drizzle(plane, t["good"], pixmap, pixfrac)
                if k == 0:
                    ww = np.where(
                        masks[idx[di]] & (weight > 1e-6) & np.isfinite(img),
                        weight * exptimes[di],
                        0,
                    )
                    den += ww
                sums[k] += np.nan_to_num(img) * ww
        arr = sums / np.where(den > 0, den, np.nan)
        ap = np.hypot(XX - (ax - mx) - dx, YY - (ay - my) - dy) <= 2.5
        if sep == 2:
            initial_images = [arr[-2], arr[-1]]
            for method, raw in zip(
                ("protected", "protected_held"), initial_images, strict=True
            ):
                image = raw - sky_plane(raw)[0]
                vals[method + "_core"] = np.sqrt(np.mean(image[CORE] ** 2))
                vals[method + "_ring"] = np.sqrt(np.mean(image[RING] ** 2))
        for name, image in zip(
            (
                "fixed",
                "field",
                "flex",
                "held_shape",
                "protected",
                "m7_delta",
                "protected_held",
            ),
            arr[1:-2],
            strict=True,
        ):
            vals[f"{name}_throughput_{sep}px"] = np.sum((arr[0] * image)[ap]) / np.sum(
                arr[0][ap] ** 2
            )
    return vals, initial_images
