"""Recover grouped PSF fits whose positive and negative components coincide."""
import numpy as np
from astropy.table import Table
from scipy.spatial import cKDTree


def refit_collapsed_groups(phot, init, fit_again):
    """Remove nonpositive components collapsed onto a positive co-fit and refit.

    Photutils qfit is signed for a negative fitted flux. Ordinary minimum-qfit
    duplicate selection can therefore discard a real star for a negative
    component, which is then removed by the positive-flux cut. Simply dropping
    that negative component would leave its inflated positive partner.

    Refit the *entire original group* on the same data, mask, uncertainties,
    sky estimator and fit geometry, with only these collapsed components
    omitted. IDs and the untouched groups retain their original identities.
    """
    result = phot.results
    flux = np.asarray(result["flux_fit"], float)
    xy = np.column_stack((result["x_fit"], result["y_fit"])).astype(float)
    groups = np.asarray(result["group_id"])
    ids = np.asarray(result["id"], int)
    valid = np.flatnonzero(np.isfinite(xy).all(axis=1) & np.isfinite(flux))
    if not len(valid) or not np.any(flux[valid] <= 0):
        return 0
    pairs = valid[cKDTree(xy[valid]).query_pairs(1., output_type="ndarray")]
    a, b = pairs.T
    mixed = (groups[a] == groups[b]) & ((flux[a] > 0) != (flux[b] > 0))
    if not np.any(mixed):
        return 0
    a, b = a[mixed], b[mixed]
    drop = np.zeros(len(result), dtype=bool)
    drop[np.where(flux[a] > 0, b, a)] = True
    affected = np.isin(groups, groups[drop])
    # Explicitly pinned candidates must stay in the fit under the pre-existing
    # keep_in_fit contract. A mixed group touching one keeps the original fit.
    if "keep_in_fit" in init.colnames:
        seed_ids = init["id"] if "id" in init.colnames else np.arange(1, len(init) + 1)
        pinned_ids = np.asarray(seed_ids)[np.asarray(init["keep_in_fit"], bool)]
        pinned = np.isin(ids, pinned_ids)
        affected &= ~np.isin(groups, groups[pinned])
    drop &= affected
    members = np.flatnonzero(affected & ~drop)
    if not len(members):
        return 0
    seeds = Table()
    for key in ("id", "group_id", "x_init", "y_init", "flux_init"):
        seeds[key] = result[key][members]
    fitted = fit_again(seeds)
    # Photutils can return groups in a different order.
    by_id = {int(x): i for i, x in enumerate(fitted["id"])}
    refit_idx = np.asarray([by_id[i] for i in ids[members]])
    fresh = fitted[refit_idx]
    fnew = np.asarray(fresh["flux_fit"], float)
    xynew = np.column_stack((fresh["x_fit"], fresh["y_fit"])).astype(float)
    invalid = (flux[members] > 0) & (~np.isfinite(fnew) | (fnew <= 0)
                                     | ~np.isfinite(xynew).all(axis=1))
    bad_groups = groups[members[invalid]]
    accept = ~np.isin(groups[members], bad_groups)
    drop &= ~np.isin(groups, bad_groups)
    if not drop.any():
        return 0
    for key in fresh.colnames:
        if key in result.colnames and key not in {"id", "group_id", "x_init", "y_init", "flux_init"}:
            result[key][members[accept]] = fresh[key][accept]
    phot.results = result[~drop]
    if phot.init_params is not None:
        if "id" in phot.init_params.colnames:
            phot.init_params = phot.init_params[~np.isin(phot.init_params["id"], ids[drop])]
        elif len(phot.init_params) == len(drop):
            phot.init_params = phot.init_params[~drop]
    phot.__dict__.pop("_model_image_params", None)
    return int(drop.sum())
