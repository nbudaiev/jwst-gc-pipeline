"""Independent detector-frame predictions and provenance for NIRCam m7 renders."""
from hashlib import sha256
from pathlib import Path

import numpy as np
from astropy.table import Table

from jwst_gc_pipeline.atomic_io import atomic_write


def catalog_digest(path):
    digest = sha256()
    with open(path, 'rb') as file:
        for block in iter(lambda: file.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read_predictions(path, catalog, satrow):
    """Read independent, bounded offsets keyed to a frame and original catalog row.

    An ECSV contains frame (original filename with extension), row (zero-based),
    dx/dy (native detector pixels), dlogflux (natural logarithm), and the
    exact merged catalog SHA256 in the table metadata. Unlisted rows keep the
    original model. A calibration file belongs to one specific catalog.
    """
    table = Table.read(path)
    if table.meta.get('catalog_sha256') != catalog_digest(catalog):
        raise ValueError('render predictions belong to a different merged catalog')
    needed = {'frame', 'row', 'dx', 'dy', 'dlogflux'}
    if not needed.issubset(table.colnames):
        raise ValueError(f'missing render prediction columns: {needed-set(table.colnames)}')
    if any(np.any(np.ma.getmaskarray(table[name])) for name in needed):
        raise ValueError('render prediction table contains missing values')
    if table['row'].dtype.kind not in 'iu':
        raise ValueError('render prediction row must be an integer')
    rows = np.asarray(table['row'])
    if np.any((rows < 0) | (rows >= len(satrow))):
        raise ValueError('render prediction row outside merged catalog')
    if np.any(satrow[rows]):
        raise ValueError('render predictions may only select ordinary catalog rows')
    offsets = np.column_stack([np.asarray(table[k], dtype=float)
                               for k in ('dx', 'dy', 'dlogflux')])
    if (not np.isfinite(offsets).all() or
            np.any(np.hypot(offsets[:, 0], offsets[:, 1]) > .2) or
            np.any(abs(np.expm1(np.clip(offsets[:, 2], -1, 1))) > .12)):
        raise ValueError('nonfinite or excessive render prediction (>0.2 px or >12% flux)')
    result = {}
    for frame, row, delta in zip(table['frame'], rows, offsets):
        frame = str(frame)
        if not frame or Path(frame).name != frame:
            raise ValueError('render prediction frame must be a basename')
        by_row = result.setdefault(frame, {})
        if row in by_row:
            raise ValueError(f'duplicate render prediction for {frame}, row {row}')
        by_row[row] = delta
    return result


def core_saturated(x, y, dq):
    """Any SATURATED flag within 2 pixels of the projected catalog position."""
    hit = np.zeros(len(x), dtype=bool)
    ix, iy = np.rint(x).astype(int), np.rint(y).astype(int)
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            cx, cy = ix+dx, iy+dy
            inside = ((cx >= 0) & (cy >= 0) & (cx < dq.shape[1]) & (cy < dq.shape[0])
                      & ((cx-x)**2 + (cy-y)**2 <= 4))
            idx = np.flatnonzero(inside)
            hit[idx] |= (dq[cy[idx], cx[idx]] & 2) != 0
    return hit


def apply_predictions(predict, rows, x, y, flux, sat):
    """Return copies. Repeated/chunked renders must see identical inputs."""
    delta = np.zeros((len(rows), 3))
    for i, row in enumerate(rows):
        if not sat[i] and row in predict:
            delta[i] = predict[row]
    return x+delta[:, 0], y+delta[:, 1], flux*np.exp(delta[:, 2])


def write_audit(path, frame, catalog, origin, rows, x, y, merged_flux, rx, ry,
                render_flux, route, sat, predictions, cover_mode='', sat_model=''):
    """Positions are zero-based parent detector pixels; satstar light is upstream."""
    table = Table(dict(row=rows, x_catalog=x+origin[0], y_catalog=y+origin[1],
                       flux_catalog=merged_flux, x_render=rx+origin[0],
                       y_render=ry+origin[1], flux_merged_render=render_flux,
                       route=route, core_saturated=sat))
    table.meta.update(FRAME=frame, CATALOG=Path(catalog).name,
                      PREDICT=Path(predictions).name if predictions else 'NONE',
                      XFRAME='DETECTOR_ZERO_BASED', COVER=cover_mode,
                      SATMODEL=Path(sat_model).name if sat_model else 'NONE')
    with atomic_write(path, hidden=True) as dest:
        table.write(dest, overwrite=True)
