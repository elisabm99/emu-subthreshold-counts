"""
The linear fit baseline of the note (Sec. 3.2): a ridge regression from pixel
histograms of the images to the source counts, at the two aggregation levels.

    python3 linear_fit_baseline.py            # both levels
    python3 linear_fit_baseline.py tile       # per tile only
    python3 linear_fit_baseline.py map        # per map only

Inputs per tile (128x128 pixels): the fractions of pixels falling in fixed
brightness bins of width 25 uJy/beam, for the restored image (bins from
-400 to +600 uJy/beam plus two overflow bins, 42 numbers) and the residual
image (-400 to +400 plus overflow, 34 numbers); 76 numbers per tile.
  per tile: the 76 numbers of one tile -> its counts in the 10 flux bins
            (ridge on the counts themselves);
  per map : the 76 numbers averaged over the 400 tiles -> the map's mean
            counts per tile (ridge on the log counts; this is the orange
            curve of the note, the estimator the aggregation network is
            compared to).
Features are standardized with the training mean and spread; the ridge
strength is chosen by leave-one-out cross-validation on the training set
(scikit-learn RidgeCV). Negative predictions are clipped to zero.

The histograms are computed once from the FITS images and cached in
hist_summaries.npz in this folder (key 'H_<i>', shape (400, 76), float32).
The shipped cache covers all maps, so the script runs without the images.
Labels (true counts per tile) are built from the catalogs npzs/allfluxes_<i>.npz.

Both levels verify themselves against the shipped reference predictions
(ref_linear_tile.npz, ref_linear_map.npz) and stop if they cannot reproduce
them. Outputs: linear_<level>_preds_<set>.npz with arrays y, pred, maps.
"""
import numpy as np, os, sys, time

PKG = os.path.dirname(os.path.abspath(__file__))
# Data root: the folder holding npzs/ and images_v1/. Default: the package's
# parent directory; override with the environment variable RADIO_DATA.
DATA = os.environ.get('RADIO_DATA', os.path.dirname(PKG))
os.chdir(DATA)
# Folder names (inside DATA) or absolute paths of the images and the label
# catalogs; override with RADIO_IMAGES / RADIO_LABELS.
IMG = os.environ.get('RADIO_IMAGES', 'images_v1')
LAB = os.environ.get('RADIO_LABELS', 'npzs')
# Label format: 'catalogs' = allfluxes_<i>.npz (+ bin edges from histograms_1.npz),
# 'histograms' = precomputed per-tile counts, key 'histograms' of histograms_<i>.npz.
LABFMT = os.environ.get('RADIO_LABEL_FORMAT', 'catalogs')
LABFILE = lambda i: f'{LAB}/histograms_{i}.npz' if LABFMT == 'histograms' else f'{LAB}/allfluxes_{i}.npz'
LEVELS = sys.argv[1:] or ['tile', 'map']
assert all(l in ('tile', 'map') for l in LEVELS)

BINS = np.load(f'{LAB}/histograms_1.npz')['bins_edges'] if LABFMT == 'catalogs' else None
# Tile size in pixels (RADIO_TILE): 128 for the 2560x2560 maps, 256 for the 5120x5120
# maps -- both give the same 20x20 grid of 400 tiles.
TILE = int(os.environ.get('RADIO_TILE', '128'))
# After moving to other images, the checks against the shipped reference
# predictions no longer apply: RADIO_SKIP_CHECKS=1 skips them.
CHECK = os.environ.get('RADIO_SKIP_CHECKS', '0') != '1'
EDGES_IMG = np.concatenate([[-np.inf], np.arange(-400e-6, 600e-6+1e-9, 25e-6), [np.inf]])
EDGES_RES = np.concatenate([[-np.inf], np.arange(-400e-6, 400e-6+1e-9, 25e-6), [np.inf]])

def tile_labels(i):
    """True counts per tile (400, 10) from the catalog, in image-tile order."""
    if LABFMT == 'histograms':
        return np.load(LABFILE(i))['histograms'].astype(float)
    d = np.load(f'{LAB}/allfluxes_{i}.npz')
    fl, px, py = d['fluxes'], d['pixx'], d['pixy']
    ta = np.clip(((px-1)//256).astype(int), 0, 19)
    tb = np.clip(((py-1)//256).astype(int), 0, 19)
    out = np.zeros((400, 10)); fb = np.digitize(fl, BINS)-1
    okk = (fb >= 0) & (fb < 10)
    np.add.at(out, (ta[okk]*20+tb[okk], fb[okk]), 1)
    return out

def blockshaped(a, n):
    h, w = a.shape
    return a.reshape(h//n, n, -1, n).swapaxes(1, 2).reshape(-1, n, n)

def tile_fractions(img, edges):
    tiles = blockshaped(img, TILE)
    out = np.empty((tiles.shape[0], len(edges)-1))
    for t in range(tiles.shape[0]):
        out[t] = np.histogram(tiles[t].ravel(), bins=edges)[0]
    return out/(TILE*TILE)

def histograms(i):
    from astropy.io import fits
    img = fits.open(f'{IMG}/image.i.simulation.{i}.restored.fits')[0].data[0, 0].astype(float)
    res = fits.open(f'{IMG}/residual.i.simulation.{i}.fits')[0].data[0, 0].astype(float)
    return np.hstack([tile_fractions(img, EDGES_IMG),
                      tile_fractions(res, EDGES_RES)]).astype('float32')

# ---- map lists (same as the rest of the package) ----
HELD = [5, 6, 17, 18, 25, 26, 41, 42, 51, 52]
TESTF = HELD + [200+j for j in HELD]
ok = lambda i: (os.path.exists(LABFILE(i)) and os.path.getsize(LABFILE(i)) > 0)
TR = [i for i in list(range(65))+list(range(200, 257)) if i not in TESTF and ok(i)]
SETS = [('held-out', [i for i in TESTF if ok(i)]),
        ('ROI', [i for i in range(300, 400) if ok(i)]),
        ('alt', [100, 102])]      # map 101 excluded: anomalous simulation
# ---- histogram cache (one per tile size: the shipped one is for 128-px tiles) ----
CACHE = f'{PKG}/hist_summaries.npz' if TILE == 128 else f'{PKG}/hist_summaries_tile{TILE}.npz'
H = dict(np.load(CACHE)) if os.path.exists(CACHE) else {}

def img_ok(i):
    # a map is usable if it is cached, or if its image gives exactly 20x20
    # tiles of TILE px (e.g. map 62 is 2560 px in the 5120-px folder: skipped)
    if f'H_{i}' in H:
        return True
    from astropy.io import fits
    p = f'{IMG}/image.i.simulation.{i}.restored.fits'
    return os.path.exists(p) and fits.getheader(p)['NAXIS1'] == 20*TILE
TR = [i for i in TR if img_ok(i)]
SETS = [(name, [i for i in idx if img_ok(i)]) for name, idx in SETS]
ALL = TR + [i for _, idx in SETS for i in idx]
missing = [i for i in ALL if f'H_{i}' not in H]
if missing:
    t0 = time.time()
    print('computing histograms for %d maps from the images' % len(missing), flush=True)
    for k, i in enumerate(missing):
        H[f'H_{i}'] = histograms(i)
        if k % 20 == 0:
            print('  map %d (%d/%d, %.0fs)' % (i, k+1, len(missing), time.time()-t0), flush=True)
    np.savez(CACHE, **H)
    print('cached to', CACHE, flush=True)

from sklearn.linear_model import RidgeCV
le = lambda p, t: np.sqrt((np.log((np.maximum(p, 0)+1)/(t+1))**2).mean(0))   # log error

for level in LEVELS:
    if level == 'tile':
        feats = lambda idx: np.vstack([H[f'H_{i}'] for i in idx]).astype(float)
        labels = lambda idx: np.vstack([tile_labels(i) for i in idx])
        mapid = lambda idx: np.concatenate([np.full(400, i) for i in idx])
        Xtr, Ytr = feats(TR), labels(TR)
        mu, sd = Xtr.mean(0), Xtr.std(0)+1e-12
        r = RidgeCV(alphas=np.logspace(-3, 3, 13)).fit((Xtr-mu)/sd, Ytr)
        predict = lambda idx: np.maximum(r.predict((feats(idx)-mu)/sd), 0)
    else:
        feats = lambda idx: np.array([H[f'H_{i}'].astype(float).mean(0) for i in idx])
        labels = lambda idx: np.array([tile_labels(i).mean(0) for i in idx])
        mapid = lambda idx: np.array(idx)
        Xtr, Ytr = feats(TR), labels(TR)
        mu, sd = Xtr.mean(0), Xtr.std(0)+1e-12
        r = RidgeCV(alphas=np.logspace(-4, 3, 15)).fit((Xtr-mu)/sd, np.log(Ytr))
        predict = lambda idx: np.exp(r.predict((feats(idx)-mu)/sd))
    print('\nPER %s linear fit (ridge strength %.3g)' % (level.upper(), r.alpha_), flush=True)

    ref = np.load(f'{PKG}/ref_linear_{level}.npz') if CHECK else None
    for name, idx in SETS:
        P, Yt, M = predict(idx), labels(idx), mapid(idx)
        if CHECK:
            sel = np.isin(ref['maps'], idx)
            assert np.allclose(P, ref['pred'][sel], rtol=1e-3, atol=1e-6), \
                f'per-{level} linear fit does not reproduce the reference predictions ({name})'
        np.savez(f'{PKG}/linear_{level}_preds_{name}.npz', y=Yt, pred=P, maps=M)
        print('%-9s log error per bin %s' % (name + ':', np.round(le(P, Yt), 2)), flush=True)
    if CHECK: print('reproduces the reference predictions', flush=True)
print('DONE')
