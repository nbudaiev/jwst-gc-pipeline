"""Preserve already-rendered neighbor light when replacing a drizzled primary.

D = R_native - R_m7 is the difference of the two model images on the *same*
science. Fit to D only. The localized primary, nuisance sky and nonnegative
off-axis PSFs are identified separately. Score on the science after subtraction.
"""
import argparse
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS
from scipy import ndimage
from scipy.optimize import nnls

from scene_data import sky_plane
from color_neighbors import nearby

Y, X = np.mgrid[-10:11, -10:11]
R = np.hypot(X, Y)
CORE = R <= 3
RING = (R > 3) & (R <= 7)
TAPER = np.clip(5-R, 0, 1)
FOOT = R <= 9.5


def centered(v):
    return v - sky_plane(v)[0]


def rms(v, window):
    return np.sqrt(np.nanmean(v[window]**2))


def load(root, obs, band):
    if obs == 135:
        base = root/'detector_study'
        if band == 'F480M':
            base = base/band
        p = base/'official_m7_projection.npz'
        t = Table.read(p.with_suffix('.csv'))
        with np.load(p) as z:
            science, native, release = (z[k].copy() for k in ('science', 'same_sci', 'm7'))
            if not np.array_equal(t['star'], z['star']):
                raise ValueError('detector archive row mismatch')
        good = t['complete'] == 1
        peak = t['peak']
        bright = peak > (7000 if band == 'F212N' else 500)
    else:
        p = root/'scene_study'/'native'/f'{obs:03}_{band}.npz'
        t = Table.read(p.with_suffix('.csv'))
        with np.load(p) as z:
            if not np.array_equal(np.column_stack([t['x'], t['y']]), z['xy']):
                raise ValueError('scene archive row mismatch')
            by_name = dict(zip(z['planes'], z['images'].transpose(1, 0, 2, 3)))
            science, release = by_name['SCI'], by_name['M7']
            native = science-by_name['PROJECTED_SCI']+by_name['FRAME_PEERS']
        good = t['context_complete'] == 1
        peak, bright = t['science_peak'], t['bright'].astype(bool)
    return t, science, native, release, good, np.asarray(peak), bright


def primary_model(science, native):
    psf = centered(science-native)
    # The empirical native model may contain a fitted background or noisy
    # outer pixels. Those terms should not be shifted around as neighbor PSFs.
    p = np.nan_to_num(psf) / np.nanmax(psf[CORE])
    taper = np.clip((10-R)/2, 0, 1)
    p = np.maximum(p*taper, 0)
    # Finite differences span centroid, width and two ellipticity terms.
    py, px = np.gradient(p)
    fields = [p, px, py, X*px+Y*py, X*px-Y*py, X*py+Y*px]
    star = np.stack(fields, -1)*np.clip(7-R, 0, 1)[..., None]
    plane = np.stack([np.ones_like(X), X/10, Y/10], axis=-1)
    return p, np.concatenate([star, plane], axis=-1), star.shape[-1]


def fit_components(diff, psf, design, nprimary, external=()):
    ok = FOOT & np.isfinite(diff)
    # Scale the central mismatch, sky, and companion equations comparably
    # while preventing a single huge central residual from mimicking a neighbor.
    weight = np.where(R[ok] <= 2, .6, 1.)
    a = design[ok]*weight[:, None]
    z = diff[ok]*weight
    projected = np.linalg.pinv(a, rcond=1.e-6)
    provisional = diff - design@(projected@z)
    valid = np.isfinite(provisional)
    floor = max(.01, 1.4826*np.median(abs(provisional[ok & (R > 5)]
                                  - np.median(provisional[ok & (R > 5)]))))
    # Model-difference peaks correspond to light present in m7's model.
    smooth = ndimage.gaussian_filter(np.where(valid, provisional, 0), .65)
    maxima = (smooth == ndimage.maximum_filter(smooth, 3)) & (R >= 2.3) & (R <= 8.2)
    iy, ix = np.where(maxima & (smooth > 2.5*floor))
    loc = list(external)
    # External SW peaks fix unresolved positions. Additional peaks account
    # for red sources which have no detectable shortwave counterpart.
    for k in np.argsort(smooth[iy, ix])[::-1][:6]:
        u, v = ix[k], iy[k]
        cut = smooth[v-1:v+2, u-1:u+2]
        wt = np.maximum(cut-np.min(cut), 0)
        if wt.sum() > 0:
            sy, sx = np.mgrid[-1:2, -1:2]
            q = (u-10+np.sum(sx*wt)/wt.sum(), v-10+np.sum(sy*wt)/wt.sum())
            if all(np.hypot(q[0]-px, q[1]-py) > 1.6 for px, py in loc):
                loc.append(q)
    # psf is at the center's subpixel phase. Shift by its centroid offset
    # when placing it at an externally measured position.
    w = psf*np.exp(-R**2/5)
    cx = 1.45*np.sum(X*w)/w.sum()
    cy = 1.45*np.sum(Y*w)/w.sum()
    neighbors = [ndimage.shift(psf, (v-cy, u-cx), order=3, mode='constant')
                 for u, v in loc]
    if neighbors:
        h = np.stack(neighbors, -1)
        b = h[ok]*weight[:, None]
        # Partial out all central/sky terms, then solve positive companion fluxes.
        norm = b-a@(projected@b)
        amplitudes = nnls(norm, z-a@(projected@z))[0]
        other = h@amplitudes
        nfound = int(np.sum(amplitudes > 2.5*floor))
    else:
        other = np.zeros_like(diff)
        nfound = 0
    primary = design[..., :nprimary]@(projected@(z-other[ok]*weight))[:nprimary]
    return other, primary, nfound, loc


def color_maps(stack, folder, obs):
    names = [f'jw10678-o{obs:03}_t001_nircam_clear-{s}' for s in
        ('f212n-merged_i2d.fits', 'f212n-merged_resbgsub_hybpsf_m7_daophot_basic_mergedcat_residual_i2d.fits',
         'f480m-merged_i2d.fits')]
    short, residual, long = [stack.enter_context(fits.open(folder/f)) for f in names]
    return ((WCS(short['SCI'].header).celestial, short['SCI'].data, residual['SCI'].data,
             short['ERR'].data), WCS(long['SCI'].header).celestial)


def heldout_blend(m7, alternate):
    # Predict a disjoint two-by-two pixel block using the other three block
    # classes. Choose the core and ring fractions independently. Pixels in
    # different folds can still be correlated by the original drizzle.
    d = alternate-m7
    blocks = ((X//2)%2)+2*((Y//2)%2)
    out = m7.copy()
    for z in (CORE, RING):
        finite = z & np.isfinite(d+m7)
        for fold in range(4):
            train = finite & (blocks != fold)
            test = finite & (blocks == fold)
            coef = np.clip(-np.sum(d[train]*m7[train]) /
                           max(np.sum(d[train]**2), 1.e-15), 0, 1)
            out[test] += coef*d[test]
    return out


def process(root, folder, out):
    out.mkdir(exist_ok=True, parents=True)
    rows, inject = [], []
    for obs in (68, 118, 135):
        with ExitStack() as stack:
            sw, lw = color_maps(stack, folder, obs)
            for band in ('F212N', 'F480M'):
                t, sci, native, m7, use, peak, bright = load(root, obs, band)
                if obs == 135:
                    # o135's input 'complete' checks the center. Across the full
                    # radius-ten aperture, every contributing exposure ID must
                    # belong to the set actually re-rendered for this star.
                    prefix = f'jw10678-o{obs:03d}_t001_nircam_clear-{band.lower()}-merged_i2d.fits'
                    science_h = stack.enter_context(fits.open(folder/prefix))
                    ctx = science_h['CON'].data
                    base = root/'detector_study' if band == 'F212N' else root/'detector_study'/band
                    corrections = np.load(base/'official_cal_corrections.npz')
                    detector = 'nrcb4' if band == 'F212N' else 'nrcblong'
                    frames = [str(n).split('_') for n in science_h['HDRTAB'].data['FILENAME']]
                    bit_for = {int(parts[2])-1: idx for idx, parts in enumerate(frames)
                               if parts[3] == detector}
                    for j in np.flatnonzero(use):
                        xx, yy = int(t['x'][j]), int(t['y'][j])
                        patch = ctx[:, yy-10:yy+11, xx-10:xx+11]
                        allowed = np.zeros(ctx.shape[0],dtype=np.uint32)
                        for d in corrections['dither'][corrections['star'] == t['star'][j]]:
                            k = bit_for[int(d)]
                            allowed[k//32] |= np.uint32(1) << np.uint32(k%32)
                        original = patch[:, R<=10].astype(np.uint32)
                        use[j] = ((patch.shape[1:] == X.shape) and np.all(original.any(axis=0))
                                  and not np.any(original & ~allowed[:,None]))
                indices = np.flatnonzero(use)
                tests = set(np.random.default_rng(10678+obs).choice(indices, min(20,len(indices)), replace=False))
                for i in indices:
                    n = centered(native[i])
                    m = centered(m7[i])
                    p, design, nprimary = primary_model(sci[i], n)
                    x, y = t[i]['x'], t[i]['y']
                    ext = nearby(*lw.pixel_to_world_values(x, y), sw, lw) if band == 'F480M' else []
                    diff = n-m
                    outer = (R > 7) & (R <= 10)
                    row = dict(obs=obs, band=band, x=int(x), y=int(y), peak=peak[i],
                               bright=int(bright[i]), external=len(ext))
                    for label, im in [('m7', m), ('native', n)]:
                        vals = im[outer]
                        row[label+'_annular_mad'] = 1.4826*np.nanmedian(abs(vals-np.nanmedian(vals)))
                    for marker, extpos in [('model', []), ('sw', ext)]:
                        other, primary, nfound, loc = fit_components(diff, p, design, nprimary, extpos)
                        row[marker+'_neighbors'] = nfound
                        versions = {'restore': n-other, 'taper': m+TAPER*(diff-other),
                                    'onaxis': m+TAPER*primary,
                                    'cv': heldout_blend(m,n-other)}
                        for name, v in versions.items():
                            for zone, mask in [('core',CORE),('ring',RING)]:
                                row[marker+'_'+name+'_'+zone] = rms(v, mask)
                        if marker=='sw':
                            row['other_core'] = rms(other, CORE)
                            row['other_ring'] = rms(other, RING)
                    for name,v in [('m7',m),('native',n),('taper_only',m+TAPER*diff), ('cv_native',heldout_blend(m,n))]:
                        for zone,mask in [('core',CORE),('ring',RING)]:
                            row[name+'_'+zone]=rms(v,mask)
                    rows.append(row)
                    if i in tests:
                        for sep in (2, 3, 5):
                            ang=np.random.default_rng([obs,i,sep]).uniform(0,2*np.pi)
                            u,v=sep*np.cos(ang),sep*np.sin(ang)
                            signal=ndimage.shift(ndimage.gaussian_filter(p,.3),(v,u),order=3)*.03*peak[i]
                            # Simulate a companion already present in the m7 model. The
                            # native single-source residual contains its full flux.
                            for mode, positions in [('unlisted',ext),('position',list(ext)+[(u,v)])]:
                                pre = fit_components(diff,p,design,nprimary,positions)[0]
                                post = fit_components(diff+signal,p,design,nprimary,positions)[0]
                                ap=np.hypot(X-u,Y-v)<2.5
                                recovered=np.sum((post-pre)[ap]*signal[ap])/np.sum(signal[ap]**2)
                                hybrid_before = heldout_blend(m,n-pre)
                                hybrid_after = heldout_blend(m,n+signal-post)
                                norm = np.sum(signal[ap]**2)
                                hybrid_remaining = np.sum((hybrid_after-hybrid_before)[ap]*signal[ap])/norm
                                # An uncatalogued source adds the same signal to both residuals;
                                # their difference and the fitted neighbor model stay fixed.
                                sky_after = heldout_blend(m+signal,n+signal-pre)
                                sky_throughput = np.sum((sky_after-hybrid_before)[ap]*signal[ap])/norm
                                inject.append(dict(obs=obs, band=band, sep=sep, mode=mode,
                                                   x=x, y=y, old_model_recovered=recovered,
                                                   hybrid_remaining=hybrid_remaining,
                                                   sky_throughput=sky_throughput))
        print(obs, len(rows), flush=True)
    Table(rows).write(out/'neighbor_stars.ecsv', overwrite=True)
    Table(inject).write(out/'neighbor_injections.ecsv', overwrite=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace',type=Path,required=True)
    parser.add_argument('--mosaics',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    process(args.workspace,args.mosaics,args.out)
