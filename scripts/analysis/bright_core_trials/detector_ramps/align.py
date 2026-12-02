"""Independent surrounding-field registration for native star matching."""

import numpy as np
from scipy import ndimage, optimize

SIDE = 64
Y, X = np.mgrid[-SIDE : SIDE + 1, -SIDE : SIDE + 1]
RR = np.hypot(X, Y)


def register(a, w, coords, target):
    ax, ay = w.world_to_pixel_values(*coords)
    # Register to the release from the surrounding stars, excluding the test
    # feature and every pixel within 8 mosaic pixels of it.
    broad = (RR > 8) & (RR < 53)

    def whiten(z):
        lo, hi = np.nanpercentile(z[broad], [20, 95])
        return np.clip(np.arcsinh((z - lo) / max(hi - lo, 1e-6) * 3), -0.5, 3)

    ref = whiten(target)

    def project(delta):
        return ndimage.map_coordinates(
            a, [ay + delta[1], ax + delta[0]], order=1, mode="constant", cval=np.nan
        )

    def loss(delta):
        v = whiten(project(delta))
        ok = broad & np.isfinite(v) & np.isfinite(ref)
        if ok.sum() < 300:
            return 4.0
        return 1 - np.corrcoef(v[ok], ref[ok])[0, 1]

    starts = [(x, y) for x in range(-10, 11, 2) for y in range(-10, 11, 2)]
    init = min(starts, key=loss)
    sol = optimize.minimize(
        loss,
        init,
        method="Powell",
        bounds=[(v - 2.1, v + 2.1) for v in init],
        options={"xtol": 0.015},
    )
    return project(sol.x), sol.x, 1 - sol.fun
