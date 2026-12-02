"""Two fits of the same size can use different detector PSFs."""
import numpy as np
import pytest
from astropy.table import Table

photutils = pytest.importorskip('photutils')
from photutils.psf import ImagePSF, SourceGrouper
from jwst_gc_pipeline.photometry.psf_fitting import _GLOBAL_FLAT_MODEL_CACHE, _make_psfphotometry


@pytest.mark.skipif(not _GLOBAL_FLAT_MODEL_CACHE, reason='Unaffected Photutils release')
def test_same_size_group_uses_current_frame_psf():
    sources = Table(dict(x_init=[9., 12.], y_init=[10., 11.], flux_init=[100., 60.]))
    xx, yy = np.meshgrid(np.arange(5, 17), np.arange(5, 17))
    groups = []
    sy, sx = np.mgrid[-6:7, -6:7]
    for sigma in (0.7, 1.6, 0.7):
        image = np.exp(-(sx**2 + sy**2) / (2 * sigma**2))
        psf = ImagePSF(image / image.sum())
        fit = _make_psfphotometry(psf_model=psf, fit_shape=(9, 9),
                                  grouper=SourceGrouper(5.), localbkg_estimator=None)
        model = fit._psf_fitter.make_psf_model(sources)
        expected = sum(psf.evaluate(xx, yy, f, x, y)
                       for x, y, f in zip(sources['x_init'], sources['y_init'],
                                          sources['flux_init']))
        np.testing.assert_allclose(model(xx, yy), expected, rtol=1.e-14)
        groups.append(model)  # Keep earlier classes live, as in an extraction process.
