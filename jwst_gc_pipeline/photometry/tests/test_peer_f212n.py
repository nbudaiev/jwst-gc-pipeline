"""A frame-calibrated render should only edit an ordinary, unsaturated native core."""

import numpy as np
from scipy.spatial import cKDTree
from stdatamodels.jwst.datamodels import dqflags

from jwst_gc_pipeline.photometry.peer_f212n import _ordinary


def test_ordinary_core_requires_forward_closure_and_usable_pixels():
    xy = np.array([11.2, 10.8])
    flux = np.array([100.0])
    tree = cKDTree([xy])
    yy, xx = np.mgrid[:23, :23]
    reference = flux[0] * np.exp(-((xx - xy[0]) ** 2 + (yy - xy[1]) ** 2))
    residual = np.full((23, 23), 8.5)
    inputs = [residual + reference, np.zeros_like(residual)]
    flags = np.zeros_like(residual, dtype=np.uint32)

    def stamp(left, right, bottom, top, amplitude, x, y):
        xx1 = xx[bottom:top, left:right] - x
        yy1 = yy[bottom:top, left:right] - y
        return amplitude * np.exp(-(xx1**2 + yy1**2))

    def eligible():
        return _ordinary(
            xy, tree, flux, np.array([True]), stamp, (21, 21), inputs, residual, flags
        )

    assert eligible()
    residual[11, 11] += 1.0
    assert not eligible()
    flags[11, 11] = dqflags.pixel["DO_NOT_USE"]
    assert eligible()
    flags[11, 11] |= dqflags.pixel["SATURATED"]
    assert not eligible()
    flags[:] = dqflags.pixel["NON_SCIENCE"]
    assert not eligible()
