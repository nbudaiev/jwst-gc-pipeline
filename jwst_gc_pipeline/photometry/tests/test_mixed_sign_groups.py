from types import SimpleNamespace

import numpy as np
from astropy.table import Table

from jwst_gc_pipeline.photometry.mixed_sign_groups import refit_collapsed_groups


def example():
    # The first two rows approximate the o068 NRCA3 mixed-sign fit. The third
    # row is another neighbor from the same group. The fourth is unrelated.
    t = Table(dict(id=[31, 87, 52, 9], group_id=[4, 4, 4, 11],
                   group_size=[3, 3, 3, 1], x_init=[862.3, 863.9, 865.1, 1565.],
                   y_init=[1394.4, 1394.2, 1392.2, 68.],
                   x_fit=[862.3, 862.6, 865.1, 1565.],
                   y_fit=[1394.4, 1394.3, 1392.2, 68.],
                   flux_init=[182500., 5000., 800., 100000.],
                   flux_fit=[210597., -28294., 864., 101000.],
                   qfit=[.0075, -.0516, .13, .01]))
    init = t[['id','x_init','y_init','flux_init']][::-1].copy()
    phot = SimpleNamespace(results=t, init_params=init.copy(), _model_image_params=object())
    return phot, init


def test_refits_net_flux_and_other_original_group_members():
    phot, init = example()
    def refit(seeds):
        assert list(seeds['id']) == [31, 52]
        assert list(seeds['group_id']) == [4, 4]
        fitted = seeds.copy()
        fitted['flux_fit'] = [182505., 795.]
        fitted['x_fit'] = fitted['x_init']
        fitted['y_fit'] = fitted['y_init']
        fitted['qfit'] = [.009, .08]
        fitted['group_size'] = [2, 2]
        return fitted[::-1]
    assert refit_collapsed_groups(phot, init, refit) == 1
    np.testing.assert_array_equal(phot.results['id'], [31, 52, 9])
    np.testing.assert_array_equal(phot.results['flux_fit'], [182505., 795., 101000.])
    np.testing.assert_array_equal(phot.results['group_size'], [2, 2, 1])
    np.testing.assert_array_equal(phot.init_params['id'], [9, 52, 31])
    assert '_model_image_params' not in phot.__dict__


def test_preserves_pinned_seeds_and_distinct_or_positive_pairs():
    def unexpected_call(seeds):
        raise AssertionError('This group should not be refitted')
    for kind in ('explicitly pinned', 'positive pair', 'different group', 'separated'):
        phot, init = example()
        if kind == 'explicitly pinned':
            init['keep_in_fit'] = init['id'] == 87
        elif kind == 'positive pair':
            phot.results['flux_fit'][1] = 28294.
        elif kind == 'different group':
            phot.results['group_id'][1] = 11
        else:
            phot.results['x_fit'][1] = 863.8
        assert refit_collapsed_groups(phot, init, unexpected_call) == 0
        assert len(phot.results) == 4


def test_rejects_a_refit_that_loses_an_original_positive_neighbor():
    phot, init = example()
    before = phot.results.copy()
    def refit(seeds):
        fitted = seeds.copy()
        fitted['x_fit'] = fitted['x_init']
        fitted['y_fit'] = fitted['y_init']
        fitted['flux_fit'] = [182505., np.nan]
        return fitted
    assert refit_collapsed_groups(phot, init, refit) == 0
    np.testing.assert_array_equal(phot.results.as_array(), before.as_array())
