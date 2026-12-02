"""Independent-dither fits retain injected companions and reject invalid fits."""

import numpy as np
from scipy.ndimage import shift

from jwst_gc_pipeline.photometry.cross_dither_f212n import X, Y, fit_shared_offset


def _derivatives():
    psf = 80 * np.exp(-(X**2 + Y**2) / 1.5)
    return np.stack(
        (-psf, 3 * (shift(psf, (0.0, 0.4)) - psf), 3 * (shift(psf, (0.4, 0.0)) - psf))
    )


def test_no_signal_or_coverage_returns_zero():
    d = _derivatives()
    np.testing.assert_array_equal(fit_shared_offset(np.zeros_like(X), d), np.zeros(3))
    np.testing.assert_array_equal(
        fit_shared_offset(np.full(X.shape, np.nan), d), np.zeros(3)
    )
    np.testing.assert_array_equal(
        fit_shared_offset(np.ones(X.shape), np.zeros_like(d)), np.zeros(3)
    )


def test_positive_companion_does_not_change_the_primary_fit():
    d = _derivatives()
    source = 1.4 * d[0] - 0.8 * d[1] + 0.4 * d[2]
    baseline = fit_shared_offset(source, d)
    assert baseline[0] < 0 and baseline[1] > 0 and baseline[2] < 0
    companion = -shift(d[0], (0.0, 2.0))
    plus = fit_shared_offset(source + companion, d)
    moved = np.einsum("i,ijk->jk", plus - baseline, d)
    recovered = (companion + moved)[10, 12] / companion[10, 12]
    assert 0.97 < recovered < 1.03
