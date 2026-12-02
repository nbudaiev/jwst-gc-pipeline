"""Regression checks for the image-space validation protocol."""

import numpy as np
from scene_model import FOLDS, RAD, ZONE, predict


def test_hidden_pixels_never_influence_fixed_or_adaptive_prediction():
    rng = np.random.default_rng(10678)
    data = rng.normal(size=RAD.shape)
    modes = rng.normal(size=(ZONE.sum(), 5)) * 0.1
    nuisance = rng.normal(size=(ZONE.sum(), 3)) * 0.2
    design = np.zeros(ZONE.sum()), modes, np.ones(ZONE.sum()), nuisance, None
    mask = (FOLDS != 2) & (RAD <= 7)
    altered = data.copy()
    altered[~mask] += 1.0e6
    for adaptive in (False, True):
        reference = predict(data, design, mask, adaptive=adaptive)
        assert np.array_equal(
            predict(altered, design, mask, adaptive=adaptive), reference
        )
        assert np.all(reference[~ZONE] == 0)


def test_an_entire_masked_patch_stays_out_of_the_linear_fit():
    rng = np.random.default_rng(212)
    data = rng.normal(size=RAD.shape)
    modes = rng.normal(size=(ZONE.sum(), 4))
    design = np.zeros(ZONE.sum()), modes, np.ones(ZONE.sum()), None, None
    mask = RAD > 3.7
    prediction = predict(data, design, mask)
    data[~mask] = np.nan
    assert np.array_equal(predict(data, design, mask), prediction)
