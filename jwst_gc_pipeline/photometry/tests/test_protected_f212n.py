"""Regression checks for the opt-in detector-frame F212N bright primary fit."""

import numpy as np
from astropy.table import Table

from jwst_gc_pipeline.photometry.epsf_hybrid import EPSFCore, write_epsf_core
from jwst_gc_pipeline.photometry.protected_f212n import refine


def test_protected_fit_retains_a_known_neighbor_and_honors_core_dq(tmp_path):
    oversampling, radius, sigma = 4, 12, 1.14
    oversampled_axis = np.arange(-radius*oversampling, radius*oversampling+1) / oversampling
    grid_y, grid_x = np.meshgrid(oversampled_axis, oversampled_axis)
    core = np.exp(-(grid_x**2 + grid_y**2) / (2*sigma**2)) / (2*np.pi*sigma**2)
    grid = EPSFCore(np.array([core]*4), oversampling, radius, [0, 2047], [0, 2047])
    write_epsf_core(tmp_path/'epsf_core_nrcb2_f212n.fits', grid, 'NRCB2', 'F212N')

    sources = [(x+.18, y-.23, 150000.) for x in (30,65,100) for y in (30,65,100)]
    companion = (33.5, 31.3, 1500.)
    ys, xs = np.mgrid[:130, :130]
    science = np.full(xs.shape, 21.)
    model = np.zeros(xs.shape)
    class GaussianGrid:
        @staticmethod
        def evaluate(x, y, flux, x0, y0):
            return flux / (2*np.pi*sigma**2) * np.exp(
                -((x-x0)**2 + (y-y0)**2) / (2*sigma**2))

    psf = GaussianGrid()
    guesses = []
    for x, y, flux in sources + [companion]:
        dx, dy = (.09, -.07) if flux > 10000 else (0, 0)
        guess_flux = flux*1.03 if flux > 10000 else flux
        guesses.append((x+dx, y+dy, guess_flux))
        # Production also renders each primary over a finite square.
        for im, xx, yy, ff in [(science, x, y, flux), (model, x+dx, y+dy, guess_flux)]:
            stamp = (abs(xs-round(xx)) <= 10) & (abs(ys-round(yy)) <= 10)
            im[stamp] += psf.evaluate(xs[stamp], ys[stamp], ff, xx, yy)
    tab = Table(rows=guesses, names=('x_fit','y_fit','flux_fit'))
    tab['local_bkg'] = 21.
    mask = np.zeros(xs.shape, dtype=bool)
    mask[100,100] = True
    before = model.copy()
    count = refine(tab, model, science, np.full(xs.shape, 5.), mask, psf,
                   tmp_path, 'nrcb2', origin=(502, 723))
    assert count == 8
    assert np.sum(tab['protected_f212n']) == count
    assert not tab['protected_f212n'][-1]
    assert not tab['protected_f212n'][-2]
    assert np.array_equal(before[90:110,90:110], model[90:110,90:110])
    assert tuple(tab[-1][key] for key in ('x_fit','y_fit','flux_fit')) == companion
    # The companion's pre-existing subtraction survives the primary correction.
    assert np.max(abs((science - model - 21.)[27:35,27:37])) < 3
    assert np.all(np.asarray(tab['protected_flux_err'])[tab['protected_f212n']] > 0)
    assert np.all(np.asarray(tab['protected_core_rms'])[tab['protected_f212n']] < 1)
    # Sparse cutout: no independent peers available, no self-trained correction.
    solo = tab[:1].copy()
    unchanged = model.copy()
    assert refine(solo, model, science, np.full(xs.shape, 5.), mask, psf,
                  tmp_path, 'nrcb2') == 0
    assert np.array_equal(unchanged, model)


def test_annulus_weight_uses_no_core_pixels():
    from jwst_gc_pipeline.photometry.protected_f212n import annulus_transfer_weight, NATIVE_R
    delta = np.exp(-NATIVE_R**2/18) * 200.
    sigma = np.ones_like(delta)
    valid = np.zeros(delta.shape, dtype=bool)
    baseline = .25*delta+9
    w = annulus_transfer_weight(baseline, delta, sigma, valid)
    assert .25 < w < .26
    baseline[NATIVE_R <= 3] = 1e7
    assert annulus_transfer_weight(baseline, delta, sigma, valid) == w


def test_bright_primary_recruits_overlapping_seed_stamps_up_to_group_cap():
    from jwst_gc_pipeline.photometry.crowdsource_catalogs_long import CappedSourceGrouper
    from jwst_gc_pipeline.photometry.protected_f212n import BrightWingGrouper
    data = np.zeros((90, 90))
    data[20, 20] = 25000
    xy = np.array([(20,20), (25.4,20), (17,25.6), (60,60), (65.4,60)])
    base = CappedSourceGrouper(4.6, 2)
    before = base(*xy.T)
    grouped = BrightWingGrouper(base, data, np.zeros_like(data,bool))(*xy.T)
    assert before[0] != before[1]
    assert grouped[0] == grouped[1]
    assert grouped[0] != grouped[2]  # cap prevents a third group member
    assert grouped[3] != grouped[4]  # no bright primary here
