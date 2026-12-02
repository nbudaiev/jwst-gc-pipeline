"""Small-patch scene models for existing SCI and rendered-source mosaics.

Templates are in integer-peak-centered native pixels. A posterior update subtracts
only the primary-star component. The latent scene term marginalizes over uncertain
off-axis flux. Its coefficients are never used to subtract sources. Calibrator
stamps, primary-star residuals and noise must all be in the same brightness units.
"""

import numpy as np
from scipy import ndimage
from scipy.linalg import cho_factor, cho_solve

YY, XX = np.mgrid[-10:11, -10:11].astype(float)
RAD = np.hypot(XX, YY)
ZONE = RAD <= 7
TAPER = np.clip(7 - RAD, 0, 1)[ZONE]


def peer_features(models, labels):
    peak = models[:, 10, 10]
    norm = models / peak[:, None, None]
    # The rendered core encodes spatial PSF, phase and drizzle information.
    desc = norm[:, 9:12, 9:12].reshape(len(models), 9)
    return np.column_stack((np.log(labels[:, 7]), labels[:, 4:6], desc))


def physical(model):
    # Derivatives of the target's actual sampled stellar model. The taper limits
    # any effect on distant neighbors embedded in the production rendered scene.
    deriv = []
    for delta in ((0, 0.12), (0.12, 0)):
        minus = ndimage.shift(model, tuple(-d for d in delta), order=3, mode="nearest")
        plus = ndimage.shift(model, delta, order=3, mode="nearest")
        deriv.append((plus - minus) / 0.24)
    return (
        np.stack((0.03 * model, 0.06 * deriv[0], 0.06 * deriv[1]), axis=-1)[ZONE]
        * TAPER[:, None]
    )


def neighbor_terms(ref_psf):
    # A catalogue-free prior on spatially unresolved neighbors at unknown angle.
    # Samples on each annulus distribute its integrated prior variance over angles.
    cols = []
    for radius, sigma in ((2.2, 0.045), (4, 0.04), (6, 0.03)):
        for angle in np.arange(8) * np.pi / 4:
            dy, dx = radius * np.sin(angle), radius * np.cos(angle)
            cols.append(
                sigma
                * ndimage.shift(ref_psf, (dy, dx), order=3, mode="nearest")[ZONE]
                / np.sqrt(8)
            )
    return np.stack(cols, axis=1)


def update(data, mean, modes, uncertainty, obs_mask, nuisance=None):
    """Return marginal posterior primary correction from specified observed pixels.

    Mode columns include their prior standard deviation. Nuisance columns may
    represent adjacent catalog sources and are retained in the output image.
    """
    basis = modes if nuisance is None else np.column_stack((modes, nuisance))
    weighted = basis[obs_mask] / uncertainty[obs_mask, None]
    gram = weighted.T @ weighted
    np.fill_diagonal(gram, gram.diagonal() + 1)
    resid = (data - mean)[obs_mask] / uncertainty[obs_mask]
    coefficients = cho_solve(
        cho_factor(gram, check_finite=False), weighted.T @ resid, check_finite=False
    )
    return mean + modes @ coefficients[: modes.shape[1]]


def calibration(ref, resids, model, features, i, labels):
    d = (features[ref] - features[i]) / np.r_[0.65, 0.9, 0.9, np.full(9, 0.48)]
    d2 = np.sum(d * d, axis=1)
    k = min(150, len(ref))
    ii = np.argpartition(d2, k - 1)[:k]
    sel = ref[ii]
    rel = np.exp(-0.65 * (d2[ii] - d2[ii].min()) / max(1.0, np.median(d2[ii])))
    v = resids[sel][:, ZONE] / labels[sel, 7, None]
    f = np.log(labels[sel, 7] / labels[i, 7])
    # Faint and bright residuals differ systematically. Interpolate at the
    # target brightness with a clipped local slope in each native image pixel.
    f = np.clip(f, -2, 2)
    A = np.column_stack((np.ones(len(f)), f))
    weights = rel[:, None] * np.ones_like(v)
    for _ in range(3):
        s0 = weights.sum(axis=0)
        s1 = (weights * f[:, None]).sum(axis=0)
        s2 = (weights * f[:, None] ** 2).sum(axis=0) + 3
        b0 = (weights * v).sum(axis=0)
        b1 = (weights * v * f[:, None]).sum(axis=0)
        det = s0 * s2 - s1 * s1
        beta = np.asarray([(b0 * s2 - b1 * s1) / det, (b1 * s0 - b0 * s1) / det])
        diff = v - A @ beta
        mad = np.maximum(
            0.0005, 1.4826 * np.median(abs(diff - np.median(diff, axis=0)), axis=0)
        )
        weights = rel[:, None] * np.minimum(1, 2 * mad / np.maximum(abs(diff), 1e-8))
    centered = np.clip(diff, -3 * mad, 3 * mad) * np.sqrt(rel[:, None])
    u, s, vh = np.linalg.svd(centered, full_matrices=False)
    basis = vh[:8].T * s[:8] / np.sqrt(rel.sum())
    tail = (centered - (u[:, :8] * s[:8]) @ vh[:8]) / np.sqrt(rel[:, None])
    scatter = np.maximum(0.0006, 1.4826 * np.median(abs(tail), axis=0))
    psf = np.median(model[sel] / labels[sel, 7, None, None], axis=0)
    return beta[0], basis, scatter, psf


CORE = RAD <= 3
RING = (RAD > 3) & (RAD <= 7)
SKY = (RAD >= 8) & (RAD <= 10)
FOLDS = ((XX.astype(int) + 10) // 2 % 2) + 2 * ((YY.astype(int) + 10) // 2 % 2)


def source_design(filt, ref, residuals, model, features, i, labels, err):
    """Calibrate the prior excluding every source within 64 pixels in both axes."""
    mean, basis, scatter, psf = calibration(ref, residuals, model, features, i, labels)
    peak, noise = labels[i, 7:9]
    phys = physical(model[i] / peak)
    modes = np.column_stack((basis, 0.4 * phys))
    if filt == "F480M":
        taper = np.clip((4.75 - RAD[ZONE]), 0, 1)
        scatter = 2 * scatter
    else:
        taper = np.clip(7 - RAD[ZONE], 0, 1)
    unc = np.sqrt(
        (err[ZONE] / peak) ** 2 + (noise / peak) ** 2 + 0.0008**2 + scatter**2
    )
    return mean * taper, modes * taper[:, None], unc, neighbor_terms(psf), psf


def predict(data, design, train, adaptive=False):
    """Predict a source subtraction; optional nested validation selects its strength."""
    m, B, unc, N, _ = design

    def corr(mask):
        return update(data[ZONE], m, B, unc, mask[ZONE], N)

    result = corr(train)
    if adaptive:
        inner = np.zeros_like(result)
        for k in range(4):
            test = (FOLDS == k) & train
            if test.any():
                held = corr(train & ~test)
                inner[test[ZONE]] = held[test[ZONE]]
        use = train[ZONE] & (RAD[ZONE] <= 3.5)
        # Constant variance within a stamp prevents central ERR structure
        # determining which residual sign is accepted. Smooth toward unity.
        norm = inner[use] @ inner[use]
        regular = 7 * np.median(unc[use]) ** 2
        scale = np.clip(
            (inner[use] @ data[ZONE][use] + regular) / (norm + regular), 0, 1
        )
        result = result * scale
    image = np.zeros_like(data)
    image[ZONE] = result
    return image


def sky_plane(stamp):
    a = np.stack((np.ones_like(XX), XX / 10, YY / 10), -1)
    good = SKY & np.isfinite(stamp)
    for _ in range(3):
        b = np.linalg.lstsq(a[good], stamp[good], rcond=None)[0]
        residual = stamp - a @ b
        med = np.median(residual[good])
        noise = max(1e-6, 1.4826 * np.median(abs(residual[good] - med)))
        good = SKY & (abs(residual - med) < 3.5 * noise)
    return a @ b, noise
