from pathlib import Path

import numpy as np
import pytest
from astropy.table import Table
from jwst_gc_pipeline.photometry.render_predictions import (
    apply_predictions, catalog_digest, core_saturated, read_predictions, write_audit)


def test_predictions_are_tied_to_frame_and_catalog(tmp_path):
    cat = tmp_path/'catalog.fits'
    Table({'flux': [1., 2., 3.]}).write(cat)
    t = Table({'frame': ['a.fits', 'b.fits'], 'row': [1, 1],
               'dx': [.02, -.05], 'dy': [0., .01], 'dlogflux': [.01, .02]})
    t.meta['catalog_sha256'] = catalog_digest(cat)
    path = tmp_path/'offsets.ecsv'
    t.write(path)
    sat = np.array([False, False, True])
    pred = read_predictions(path, cat, sat)
    x = np.array([10., 20., 30.])
    xx, yy, f = apply_predictions(pred['a.fits'], np.arange(3), x, x, x, sat)
    np.testing.assert_allclose(xx, [10, 20.02, 30])
    np.testing.assert_allclose(yy, x)
    np.testing.assert_allclose(f, [10, 20*np.exp(.01), 30])
    assert x.tolist() == [10, 20, 30]
    t.add_row(t[0])
    t.write(path, overwrite=True)
    with pytest.raises(ValueError, match='duplicate'):
        read_predictions(path, cat, sat)
    t.meta['catalog_sha256'] = 'wrong'
    t.write(path, overwrite=True)
    with pytest.raises(ValueError, match='different merged catalog'):
        read_predictions(path, cat, sat)


def test_partial_saturation_edge_and_companion_protection(tmp_path):
    dq = np.zeros((12, 12), dtype='uint32')
    dq[4, 7] = 2
    pos = np.array([6., 8., -.75])
    y = np.array([5., 6., 0.])
    flag = core_saturated(pos, y, dq)
    assert flag.tolist() == [True, False, False]
    pred = {0: [.08, .08, .02], 1: [.01, 0., 0.]}
    rx, ry, flux = apply_predictions(pred, np.arange(3), pos, y, pos, flag)
    np.testing.assert_allclose(rx, [6., 8.01, -.75])
    path = tmp_path/'audit.fits'
    write_audit(path, 'frame.fits', 'cat.fits', (300,500), np.arange(3),
                pos, y, pos, rx, ry, flux, ['ordinary']*3, flag, None)
    t = Table.read(path)
    np.testing.assert_allclose(t['x_render'], rx+300)
    assert t.meta['FRAME'] == 'frame.fits'
    assert t['core_saturated'].tolist() == flag.tolist()


@pytest.mark.filterwarnings('ignore::jwst_gc_pipeline.frame_wcs.MissingGwcsWarning')
def test_m7_builder_writes_routing_and_honors_only_ordinary_prediction(tmp_path, monkeypatch):
    from . import test_mergedcat_satstar_cover as cover
    from astropy.io import fits
    from jwst_gc_pipeline.photometry import crowdsource_catalogs_long as c
    grid = cover._e2e_grid()
    frame, catalog = cover._e2e_setup(tmp_path, grid)
    source = next((tmp_path/'F480M'/'pipeline').glob('*_basic_residual.fits'))
    with fits.open(source, mode='update') as hdus:
        hdus.append(fits.ImageHDU(np.zeros(cover.E2E_SHAPE, dtype='uint32'), name='DQ'))
    path = tmp_path/'predictions.ecsv'
    offsets = Table({'frame': [Path(frame).name], 'row': [2], 'dx': [.04], 'dy': [0.],
                     'dlogflux': [np.log(1.02)]})
    offsets.meta['catalog_sha256'] = catalog_digest(catalog)
    offsets.write(path)
    options = cover._e2e_options()
    options.mergedcat_render_audit = True
    options.mergedcat_render_predictions = str(path)
    monkeypatch.setattr(c.psf_preflight, 'preflight_psf_data', lambda *args: True)
    monkeypatch.setattr(c, 'get_psf_model', lambda *args, **kwargs: (grid, None))
    monkeypatch.setattr(c, 'save_residual_datamodel', lambda *args, **kwargs: None)
    monkeypatch.setattr(c, '_resample_to_i2d', lambda *args, **kwargs: 'test_i2d.fits')
    from jwst_gc_pipeline.reduction import filtering
    monkeypatch.setattr(filtering, 'get_fwhm', lambda *args: (0.164, cover.E2E_FWHM_PIX))
    c.build_mergedcat_residuals(str(tmp_path), str(tmp_path), catalog, 'F480M',
                                cover.E2E_PID, cover.E2E_FIELD, 'merged', options,
                                [frame], cover.E2E_ITER, ['basic'],
                                satstar_label=cover.E2E_SATLABEL, write_model_i2d=False)
    audit = Table.read(next((tmp_path/'F480M'/'pipeline').glob('*_render_audit.fits')))
    audit.sort('row')
    assert list(audit['route']) == ['satstar_model', 'sat_uncovered', 'ordinary']
    np.testing.assert_allclose(audit['flux_merged_render'],
                               [0., cover.E2E_FLUX['B'], 1.02 * cover.E2E_FLUX['C']])
    assert np.isnan(audit['x_render'].filled(np.nan)[0])
    assert audit['x_render'][2]-audit['x_catalog'][2] == pytest.approx(.04)


def test_prediction_blocks_edges_bad_pixels_and_known_blends():
    from jwst_gc_pipeline.photometry.render_predictions import prediction_blocks
    x = np.array([10., 12., 25., 26., 40., 1., 60.])
    y = np.array([10., 10., 15., 30., 30., 20., 30.])
    dq = np.zeros((70, 70), dtype='uint32')
    dq[14, 25] = 1
    dq[29, 26] = 2
    flag = core_saturated(x, y, dq)
    reason = prediction_blocks(x, y, dq, flag, [(42.9, 30.), (np.nan, 20.)])
    assert reason.tolist() == ['close_catalog_row', 'close_catalog_row', 'do_not_use',
                               'saturated', 'close_satstar', 'edge', '']


def test_prediction_frame_must_match_a_rendered_frame(tmp_path):
    cat = tmp_path/'cat.fits'
    Table({'flux': [1.]}).write(cat)
    t = Table({'frame': ['other.fits'], 'row': [0], 'dx': [.02], 'dy': [0.], 'dlogflux': [0.]})
    t.meta['catalog_sha256'] = catalog_digest(cat)
    path = tmp_path/'predictions.ecsv'
    t.write(path)
    with pytest.raises(ValueError, match='outside this run'):
        read_predictions(path, cat, np.zeros(1, dtype=bool), frames={'science.fits'})
