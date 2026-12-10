"""
Cache the trunk's per-tile summaries for every map, once.

The trunk (from aggregation_v3_best.keras) turns each TILE x TILE x 2 tile into 64
numbers, in prediction mode. This script runs that pass over all maps and
stores the results, so that every head downstream (trained / linear fitted /
posterior) works from the same cached summaries and never needs the images
again. Training pairs for the posterior head are then made by averaging
random subsets of a map's cached rows -- no network pass.

Output: tile_features.npz with one array per map,
        key 'F_<i>' of shape (400, 64) = per-tile summaries in tile order
        (blockshaped order, matching the training scripts).

To rerun on other maps (e.g. higher-resolution simulations), only the image
paths and the tile grid below need to change; the trunk is applied per tile
and does not care how many tiles a map has.
"""
import numpy as np, time, os, sys
from astropy.io import fits

PKG = os.path.dirname(os.path.abspath(__file__))
# Data root: the folder holding npzs/ and images_v1/. Default: the package's
# parent directory; override with the environment variable RADIO_DATA.
DATA = os.environ.get('RADIO_DATA', os.path.dirname(PKG))
os.chdir(DATA)
# Folder names (inside DATA) or absolute paths of the images and the label
# catalogs; override with RADIO_IMAGES / RADIO_LABELS.
IMG = os.environ.get('RADIO_IMAGES', 'images_v1')
LAB = os.environ.get('RADIO_LABELS', 'npzs')
# Tile size in pixels (RADIO_TILE): 128 for the 2560x2560 maps (images_v1), 256 for
# the 5120x5120 maps (images) -- both give the same 20x20 grid of 400 tiles.
TILE = int(os.environ.get('RADIO_TILE', '128'))
# Label format: 'catalogs' = allfluxes_<i>.npz (+ bin edges from histograms_1.npz),
# 'histograms' = precomputed per-tile counts, key 'histograms' of histograms_<i>.npz.
LABFMT = os.environ.get('RADIO_LABEL_FORMAT', 'catalogs')
LABFILE = lambda i: f'{LAB}/histograms_{i}.npz' if LABFMT == 'histograms' else f'{LAB}/allfluxes_{i}.npz'
# input normalisation [Jy/beam]: must be the value the network was trained with, which the
# training scripts write to input_rms.txt in this folder (RADIO_RMS, default 23e-6)
RMS = float(os.environ.get('RADIO_RMS', '23e-6'))
_rf = os.path.join(PKG, 'input_rms.txt')
if os.path.exists(_rf) and abs(float(open(_rf).read()) / RMS - 1) > 1e-6:
    sys.exit(f'RADIO_RMS = {RMS:g} but the network in {PKG} was trained with '
             f'{float(open(_rf).read()):g} (input_rms.txt): set RADIO_RMS to that value')
print(f'input normalisation RMS = {RMS*1e6:g} uJy/beam', flush=True)

def blockshaped(a, n):
    h, w = a.shape
    return a.reshape(h//n, n, -1, n).swapaxes(1, 2).reshape(-1, n, n)

def load_tiles(i):
    """One map's tiles, (400, TILE, TILE, 2), restored + residual, in units of rms."""
    img = fits.open(f'{IMG}/image.i.simulation.{i}.restored.fits')[0].data[0, 0]
    res = fits.open(f'{IMG}/residual.i.simulation.{i}.fits')[0].data[0, 0]
    return (np.stack([blockshaped(img, TILE), blockshaped(res, TILE)],
                     axis=-1)/RMS).astype('float32')

# All maps with data: training family (0-64, 200-256), ROI (300-399),
# alternative-form (100-102). Same availability filter as the training scripts.
CAND = (list(range(65)) + list(range(200, 257)) + list(range(300, 400))
        + [100, 102])   # map 101 excluded: anomalous simulation
def img_ok(i):
    # the image must exist AND give exactly 20x20 tiles of TILE px (e.g. map 62
    # is 2560 px in the 5120-px folder: skipped there instead of crashing)
    p = f'{IMG}/image.i.simulation.{i}.restored.fits'
    return os.path.exists(p) and fits.getheader(p)['NAXIS1'] == 20*TILE
ok = lambda i: (os.path.exists(LABFILE(i)) and os.path.getsize(LABFILE(i)) > 0) and img_ok(i)
MAPS = [i for i in CAND if ok(i)]

import tensorflow as tf
model = tf.keras.models.load_model(f'{PKG}/aggregation_v3_best.keras')
trunk = next(l for l in model.layers
             if isinstance(l, tf.keras.layers.TimeDistributed)).layer
trunk.jit_compile = False   # Keras turns XLA on by itself on GPU nodes; it needs ptxas there
print('trunk: %d params, %d maps to process' %
      (trunk.count_params(), len(MAPS)), flush=True)

t0 = time.time()
out = {}
for k, i in enumerate(MAPS):
    out[f'F_{i}'] = trunk.predict(load_tiles(i), batch_size=100,
                                  verbose=0).astype('float32')
    if k % 20 == 0:
        print('map %d (%d/%d, %.0fs)' % (i, k+1, len(MAPS), time.time()-t0),
              flush=True)
np.savez(f'{PKG}/tile_features.npz', **out)
print('saved step3/tile_features.npz (%.0f min)' % ((time.time()-t0)/60),
      flush=True)

# Consistency of the cache is checked downstream: run_head.py verifies the
# trained and linear heads against the saved reference predictions.
