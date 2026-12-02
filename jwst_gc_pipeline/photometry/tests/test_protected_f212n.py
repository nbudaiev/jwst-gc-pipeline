"""Regression checks for the opt-in detector-frame F212N bright primary fit."""

import numpy as np
from astropy.table import Table

from jwst_gc_pipeline.photometry.epsf_hybrid import EPSFCore, write_epsf_core
from jwst_gc_pipeline.photometry.protected_f212n import refine


def test_protected_fit_retains_a_known_neighbor_and_honors_core_dq(tmp_path):
    oversampling, radius, sigma = 4, 12, 1.14
    oversampled_axis = (
        np.arange(-radius * oversampling, radius * oversampling + 1) / oversampling
    )
    grid_y, grid_x = np.meshgrid(oversampled_axis, oversampled_axis)
    core = np.exp(-(grid_x**2 + grid_y**2) / (2 * sigma**2)) / (2 * np.pi * sigma**2)
    grid = EPSFCore(np.array([core] * 4), oversampling, radius, [0, 2047], [0, 2047])
    write_epsf_core(tmp_path / "epsf_core_nrcb2_f212n.fits", grid, "NRCB2", "F212N")

    sources = [
        (x + 0.18, y - 0.23, 150000.0) for x in (30, 65, 100) for y in (30, 65, 100)
    ]
    companion = (33.5, 31.3, 1500.0)
    ys, xs = np.mgrid[:130, :130]
    science = np.full(xs.shape, 21.0)
    model = np.zeros(xs.shape)

    class GaussianGrid:
        @staticmethod
        def evaluate(x, y, flux, x0, y0):
            return (
                flux
                / (2 * np.pi * sigma**2)
                * np.exp(-((x - x0) ** 2 + (y - y0) ** 2) / (2 * sigma**2))
            )

    psf = GaussianGrid()
    guesses = []
    for x, y, flux in sources + [companion]:
        dx, dy = (0.09, -0.07) if flux > 10000 else (0, 0)
        guess_flux = flux * 1.03 if flux > 10000 else flux
        guesses.append((x + dx, y + dy, guess_flux))
        # Production also renders each primary over a finite square.
        for im, xx, yy, ff in [
            (science, x, y, flux),
            (model, x + dx, y + dy, guess_flux),
        ]:
            stamp = (abs(xs - round(xx)) <= 10) & (abs(ys - round(yy)) <= 10)
            im[stamp] += psf.evaluate(xs[stamp], ys[stamp], ff, xx, yy)
    tab = Table(rows=guesses, names=("x_fit", "y_fit", "flux_fit"))
    tab["local_bkg"] = 21.0
    mask = np.zeros(xs.shape, dtype=bool)
    mask[100, 100] = True
    before = model.copy()
    count = refine(
        tab,
        model,
        science,
        np.full(xs.shape, 5.0),
        mask,
        psf,
        tmp_path,
        "nrcb2",
        origin=(502, 723),
    )
    assert count == 8
    assert np.sum(tab["protected_f212n"]) == count
    assert not tab["protected_f212n"][-1]
    assert not tab["protected_f212n"][-2]
    assert np.array_equal(before[90:110, 90:110], model[90:110, 90:110])
    assert tuple(tab[-1][key] for key in ("x_fit", "y_fit", "flux_fit")) == companion
    # The companion's pre-existing subtraction survives the primary correction.
    assert np.max(abs((science - model - 21.0)[27:35, 27:37])) < 3
    assert np.all(np.asarray(tab["protected_flux_err"])[tab["protected_f212n"]] > 0)
    assert np.all(np.asarray(tab["protected_core_rms"])[tab["protected_f212n"]] < 1)
    # Sparse cutout: no independent peers available, no self-trained correction.
    solo = tab[:1].copy()
    unchanged = model.copy()
    assert (
        refine(
            solo, model, science, np.full(xs.shape, 5.0), mask, psf, tmp_path, "nrcb2"
        )
        == 0
    )
    assert np.array_equal(unchanged, model)


def test_annulus_weight_uses_no_core_pixels():
    from jwst_gc_pipeline.photometry.protected_f212n import (
        NATIVE_R,
        annulus_transfer_weight,
    )

    delta = np.exp(-(NATIVE_R**2) / 18) * 200.0
    sigma = np.ones_like(delta)
    valid = np.zeros(delta.shape, dtype=bool)
    baseline = 0.25 * delta + 9
    w = annulus_transfer_weight(baseline, delta, sigma, valid)
    assert 0.25 < w < 0.26
    baseline[NATIVE_R <= 3] = 1e7
    assert annulus_transfer_weight(baseline, delta, sigma, valid) == w


def test_bright_primary_recruits_overlapping_seed_stamps_up_to_group_cap():
    from jwst_gc_pipeline.photometry.crowdsource_catalogs_long import (
        CappedSourceGrouper,
    )
    from jwst_gc_pipeline.photometry.protected_f212n import BrightWingGrouper

    data = np.zeros((90, 90))
    data[20, 20] = 25000
    xy = np.array([(20, 20), (25.4, 20), (17, 25.6), (60, 60), (65.4, 60)])
    base = CappedSourceGrouper(4.6, 2)
    before = base(*xy.T)
    grouped = BrightWingGrouper(base, data, np.zeros_like(data, bool))(*xy.T)
    assert before[0] != before[1]
    assert grouped[0] == grouped[1]
    assert grouped[0] != grouped[2]  # cap prevents a third group member
    assert grouped[3] != grouped[4]  # no bright primary here


def test_reference_wing_seed_union_excludes_core_repeats_and_distant_noise():
    from jwst_gc_pipeline.photometry.protected_f212n import restore_reference_seeds

    names = ("x_init", "y_init", "flux_init")
    seed = Table(rows=[(20.0, 20.0, 100000.0), (20.0, 26.0, 1000.0)], names=names)
    ref = Table(
        rows=[
            (20.0, 21.5, 200.0),
            (20.0, 26.2, 800.0),
            (20.0, 28.0, 700.0),
            (20.0, 33.0, 200.0),
        ],
        names=names,
    )
    merged = restore_reference_seeds(seed, ref, [[20.0, 20.0]], 1.0)
    assert list(merged["y_init"]) == [20, 26, 28]
    assert list(merged["protected_reference_seed"]) == [False, False, True]
    assert "protected_reference_seed" not in seed.colnames
