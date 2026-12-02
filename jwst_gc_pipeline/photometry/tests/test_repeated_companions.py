import astropy.units as u
import numpy as np
import pytest
from astropy.coordinates import SkyCoord
from astropy.table import Table
from jwst_gc_pipeline.photometry.repeated_companions import repeated_companion_seeds

PRIMARY = SkyCoord([266.8], [-28.4], unit="deg")
FWHM = 72 * u.mas


def frame(epoch, east=56, north=0, flux=21000, flags=0, forced=False, grouped=True):
    positions = PRIMARY.spherical_offsets_by(
        np.array([0, east]) * u.mas, np.array([0, north]) * u.mas
    )
    t = Table(
        dict(
            skycoord_centroid=positions,
            group_id=[7, 7 if grouped else 8],
            group_size=[2, 2],
            flags=[0, flags],
            forced_refit=[False, forced],
            qfit=[0.02, 0.06],
            cfit=[0.0, 0.0],
            flux_fit=[143000, flux],
            flux_err=[150, 140],
        )
    )
    t.meta.update(VISIT=1, VGROUP="02101", EXPOSURE=epoch)
    return t


def seed(tables, base=PRIMARY):
    return repeated_companion_seeds(base, tables, FWHM, 100 * u.mas)


def test_later_resolved_pair_accepted_once():
    frames = [frame(1)[:1], frame(2, 55), frame(3, 57), frame(4, 56), frame(5, 54)]
    result = seed(frames)
    assert len(result) == 1
    assert 54 < PRIMARY.separation(result).mas[0] < 58
    assert not len(seed(frames, SkyCoord([PRIMARY, result])))


@pytest.mark.parametrize(
    "candidate",
    [
        frame(2),
        frame(3, east=-56),
        frame(3, north=35),
        frame(3, flux=11000),
        frame(3, east=24),
        frame(3, flags=1),
        frame(3, forced=True),
        frame(3, grouped=False),
        frame(3, flux=850),
    ],
)
def test_two_exposures_alone_cannot_confirm(candidate):
    assert len(seed([frame(1), frame(2), candidate])) == 0


def test_missing_epoch_and_duplicate_rows_never_count_as_exposures():
    extra = frame(3)
    del extra.meta["EXPOSURE"]
    assert not len(seed([frame(1), frame(2), extra, frame(2)]))
