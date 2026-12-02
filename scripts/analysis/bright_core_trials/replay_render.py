"""Replay a one-star NIRCam cutout through the m7 builder and JWST resampling.

Generate *_F212N.npz or *_F480M.npz with dither_population.py extract.
Use the two other observations' calibration stars to predict the target's
detector pixel-phase bias. Use the remaining target dithers for its forced
catalog position and flux. The supplied empirical ePSF replaces the online
OPD lookup and STPSF grid construction. The original GWCS, DQ and variance
from the target cal frame follow the normal cutout/render/drizzle path.
"""
import argparse
from pathlib import Path
import shutil
from types import SimpleNamespace
from unittest.mock import patch
import warnings

import numpy as np
from astropy.nddata import NDData
from astropy.table import Table
from jwst.datamodels import ImageModel
from photutils.psf import GriddedPSFModel

from jwst_gc_pipeline.frame_wcs import frame_wcs
from jwst_gc_pipeline.photometry import crowdsource_catalogs_long as pipeline
from jwst_gc_pipeline.photometry.epsf_hybrid import read_epsf_core
from jwst_gc_pipeline.photometry.render_predictions import catalog_digest

from dither_population import positions


def native_offsets(archive):
    params = archive['params']
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', category=RuntimeWarning)
        diffs = positions(params, archive['train'], archive['stars'])
    dxy = np.einsum('...ij,...j->...i', archive['jac'], diffs[..., :2])
    forced = params[..., 2:4] + dxy
    error = -np.concatenate([dxy, diffs[..., 2:3]], axis=-1)
    flux = params[..., 4] * np.exp(diffs[..., 2])
    return forced, error, flux


def phase_basis(x, y):
    x, y = 2*np.pi*x, 2*np.pi*y
    return np.stack([np.ones_like(x), np.sin(x), np.cos(x), np.sin(y), np.cos(y)], axis=-1)


def calibrate(paths):
    predictors, values = [], []
    for path in paths:
        with np.load(path) as archive:
            xy, error, _ = native_offsets(archive)
            observed = np.isfinite(archive['params'][..., 0]).sum(axis=0)
            keep = np.isfinite(error).all(axis=-1) & archive['train'] & (observed >= 4)
            predictors.append(phase_basis(xy[..., 0], xy[..., 1])[keep])
            values.append(error[keep])
    a = np.concatenate(predictors)
    b = np.concatenate(values)
    coefs = []
    for k, floor in enumerate([.02, .02, .005]):
        weight = np.ones(len(a))
        for _ in range(3):
            design = a * weight[:, None]
            coef = np.linalg.solve(design.T@design + 20*np.eye(5), design.T@(b[:, k]*weight))
            residual = abs(b[:, k] - a@coef)
            scale = 3 * max(floor, np.median(residual))
            weight = np.sqrt(np.minimum(1., scale/np.maximum(residual, 1.e-8)))
        coefs.append(coef)
    return np.stack(coefs, axis=1)


def run(args):
    if args.observation not in ('068', '118', '135'):
        raise ValueError('this three-observation trial supports o068, o118 and o135')
    training = [args.native/f'{o}_{args.band}.npz' for o in ('068', '118', '135')
                if o != args.observation]
    coef = calibrate(training)
    j = args.source
    with np.load(args.native/f'{args.observation}_{args.band}.npz') as data:
        xy, _, forced_flux = native_offsets(data)
        if data['train'][j] or not np.isfinite(xy[0, j]).all():
            raise ValueError('choose an available held-out source in dither 1')
        x, y = data['params'][0, j, :2]
        sx, sy = xy[0, j]
        flux = forced_flux[0, j]
    dx, dy, dlogflux = phase_basis(sx, sy)@coef
    detector = 'nrcb2' if args.band == 'F212N' else 'nrcblong'
    frame = args.cal/f'jw10678{args.observation}001_02101_00001_{detector}_cal.fits'
    frame = frame.resolve()
    sky = frame_wcs(str(frame)).pixel_to_world(x+sx, y+sy)
    base = args.out.resolve()
    opts = SimpleNamespace(cutout_label='control',
                           cutout_region=f'{sky.ra.deg},{sky.dec.deg},1.85',
                           group=False, blur=False, desaturated=False, epsf=False,
                           each_exposure=True, target='gc', mergedcat_render_audit=True)
    _, cut, cut_base, _, _ = pipeline._prepare_cutout_input(str(frame), base, args.band, opts)
    catalog = base/'control_catalog.fits'
    Table({'ra': [sky.ra.deg], 'dec': [sky.dec.deg], 'flux_fit': [flux]}).write(
        catalog, overwrite=True)
    predictions = base/'control_predictions.ecsv'
    tab = Table({'frame': [frame.name], 'row': [0], 'dx': [dx], 'dy': [dy],
                 'dlogflux': [dlogflux]})
    tab.meta['catalog_sha256'] = catalog_digest(catalog)
    tab.write(predictions, overwrite=True)
    visit, group, exposure, det = pipeline.frame_identity(str(frame), field=args.observation)
    tags = ''.join(pipeline._predict_output_tokens(opts, visit, group, exposure, 'm7'))
    folder = Path(cut_base)/args.band/'pipeline'
    stem = str(folder/f'jw10678-o{args.observation}_t001_nircam_clear-{args.band.lower()}-'
                      f'{det}{tags}_daophot_basic_lblmerged')
    with ImageModel(cut) as model:
        science = model.data.copy()
    # Baseline raw residual + raw model reconstructs precisely the real SCI.
    pipeline.save_residual_datamodel(cut, stem+'_residual.fits', science)
    pipeline.save_residual_datamodel(cut, stem+'_model.fits', np.zeros_like(science), clear_dq=True)
    core = read_epsf_core(args.grid)
    if str(core.meta.get('FILTER', '')).upper() != args.band:
        raise ValueError('empirical grid filter does not match target')
    nodes = [(xx, yy) for yy in core.node_y for xx in core.node_x]
    grid = GriddedPSFModel(NDData(core.data, meta={'oversampling': core.oversampling,
                                                   'grid_xypos': nodes}))
    for name, pred in [('baseline', None), ('predicted', str(predictions))]:
        opts.mergedcat_render_predictions = pred
        record = []
        with patch.object(pipeline, '_render_psf_grids', return_value=lambda detector: grid), \
             patch.object(pipeline.psf_preflight, 'preflight_psf_data', return_value=True):
            output = pipeline.build_mergedcat_residuals(
                cut_base, str(base), str(catalog), args.band, '10678', args.observation,
                'merged', opts, [str(frame)], 'm7', ['basic'], write_model_i2d=False,
                perframe_record=record)
        detector_resid = record[0]['rendered'][0]
        shutil.copy2(detector_resid, base/f'{name}_detector.fits')
        shutil.copy2(output['basic'], base/f'{name}_i2d.fits')
        audit = detector_resid.replace('_mergedcat_residual.fits', '_render_audit.fits')
        shutil.copy2(audit, base/f'{name}_audit.fits')
    audit = Table.read(base/'predicted_audit.fits')
    assert str(audit['route'][0]) == 'ordinary'
    np.testing.assert_allclose(audit['x_render']-audit['x_catalog'], dx, atol=1.e-9)
    np.testing.assert_allclose(audit['flux_merged_render']/audit['flux_catalog'], np.exp(dlogflux))
    print(f'{args.band} o{args.observation}, source {j}, outputs in {base}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native', required=True, type=Path, help='dither_population extraction archives')
    parser.add_argument('--cal', required=True, type=Path, help='directory of original MAST exposures')
    parser.add_argument('--grid', required=True, type=Path, help='correct detector ePSF core FITS')
    parser.add_argument('--observation', default='135')
    parser.add_argument('--band', required=True, choices=['F212N', 'F480M'])
    parser.add_argument('--source', type=int, required=True, help='held-out index, e.g. o135 F212N 64 or F480M 152')
    parser.add_argument('--out', type=Path, required=True)
    run(parser.parse_args())
