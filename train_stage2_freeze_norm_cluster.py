"""
CLUSTER VERSION (memory-bounded). Identical to train_stage2_freeze_norm.py except:
  * the training step goes through lowmem.py: tiles pass through the trunk in
    chunks of TILE_CHUNK (default 50) with the exact same gradient, so a step
    needs ~2 GB instead of up to ~64 GB (TILE_CHUNK=0 restores the original);
  * XLA compilation is off (Keras enables it automatically on GPU nodes, and
    it would recompile for every new number of tiles);
  * TensorFlow uses SLURM_CPUS_PER_TASK threads (or N_THREADS) and does not
    grab the whole GPU;
  * prediction on a whole map (validation, calibration, tests) also runs
    in chunks (same output), and test maps are loaded one at a time.
See lowmem.py for details.

STAGE 2 of 2: the adopted training run. Warm-starts from stage 1's
aggregation_best.keras, freezes every normalization layer at its stored
constants (identical in training and prediction), and retrains. Outputs:
aggregation_v3_best.keras (THE network of the note), its training history,
the per-bin affine calibration of the trained head, and the reference
predictions agg_v3_preds_*.npz used by run_head.py's built-in checks.
Training setup (batches, augmentation, split, early stopping) is identical
to stage 1.
"""
import numpy as np, time, os, json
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
BINS = np.load(f'{LAB}/histograms_1.npz')['bins_edges'] if LABFMT == 'catalogs' else None
# RADIO_RMS: the constant every pixel is divided by before it enters the network [Jy/beam]
# (default 23e-6, Todarello et al.'s thermal noise). It is written to input_rms.txt in this
# folder, so that cache_tile_features.py and predict_emu read the same value for this network.
RMS = float(os.environ.get('RADIO_RMS', '23e-6'))
print(f'input normalisation RMS = {RMS*1e6:g} uJy/beam', flush=True)
with open(os.path.join(PKG, 'input_rms.txt'), 'w') as _f:
    _f.write(f'{RMS!r}\n')

def tile_labels(i):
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

HELD = [5, 6, 17, 18, 25, 26, 41, 42, 51, 52]
TESTF = HELD + [200+j for j in HELD]
TRAIN_ALL = [i for i in list(range(65))+list(range(200, 257)) if i not in TESTF]
def img_ok(i):
    # the image must exist AND give exactly 20x20 tiles of TILE px (e.g. map 62
    # is 2560 px in the 5120-px folder: skipped there instead of crashing)
    p = f'{IMG}/image.i.simulation.{i}.restored.fits'
    return os.path.exists(p) and fits.getheader(p)['NAXIS1'] == 20*TILE
ok = lambda i: (os.path.exists(LABFILE(i)) and os.path.getsize(LABFILE(i)) > 0) and img_ok(i)
TRAIN_ALL = [i for i in TRAIN_ALL if ok(i)]
rng = np.random.default_rng(7)
# RADIO_NVAL: number of validation maps (default 10). Above 10, the original 10
# plus extra ones drawn with a second seed, i.e. a superset of the original split.
NVAL = int(os.environ.get('RADIO_NVAL', '10'))
VAL = sorted(rng.choice(TRAIN_ALL, 10, replace=False).tolist())
if NVAL > 10:
    _rest = [i for i in TRAIN_ALL if i not in VAL]
    VAL = sorted(VAL + np.random.default_rng(8).choice(_rest, NVAL-10, replace=False).tolist())
TRAIN = [i for i in TRAIN_ALL if i not in VAL]
print('validation maps (%d):' % len(VAL), VAL, flush=True)

def load_maps(idx):
    X, Y = [], []
    for i in idx:
        img = fits.open(f'{IMG}/image.i.simulation.{i}.restored.fits')[0].data[0, 0]
        res = fits.open(f'{IMG}/residual.i.simulation.{i}.fits')[0].data[0, 0]
        X.append((np.stack([blockshaped(img, TILE), blockshaped(res, TILE)],
                           axis=-1)/RMS).astype('float16'))
        Y.append(np.log(tile_labels(i).mean(0)+1).astype('float32'))
    return X, np.array(Y)     # X: list of (400,TILE,TILE,2) float16

t0 = time.time()
Xtr, Ytr = load_maps(TRAIN)
Xv, Yv = load_maps(VAL)
print('loaded %d train + %d val maps (%.0fs)' % (len(Xtr), len(Xv), time.time()-t0), flush=True)

def augment(tiles, rng):
    """8 exact grid symmetries, independently per tile (pure re-indexing)."""
    out = np.empty_like(tiles)
    ks = rng.integers(0, 4, len(tiles)); fl = rng.integers(0, 2, len(tiles))
    for j in range(len(tiles)):
        t = np.rot90(tiles[j], ks[j], axes=(0, 1))
        out[j] = t[:, ::-1] if fl[j] else t
    return out

# RADIO_BATCH_MAPS: maps per training step (default 4)
# RADIO_NTMIN / RADIO_NTMAX: range of the number of tiles averaged per map in a
# training example (default 50-400, as in the original). Fewer tiles = noisier
# averages: a wider range for the head to learn (more robust to unfamiliar maps)
# at some cost in precision. Prediction always averages all 400 tiles.
NTMIN = int(os.environ.get('RADIO_NTMIN', '50'))
NTMAX = int(os.environ.get('RADIO_NTMAX', '400'))
assert 1 <= NTMIN <= NTMAX <= 400, 'need 1 <= RADIO_NTMIN <= RADIO_NTMAX <= 400'
print('tiles per training example: %d-%d' % (NTMIN, NTMAX), flush=True)
def make_batch(rng, bs=int(os.environ.get('RADIO_BATCH_MAPS', '4')), ntmin=NTMIN, ntmax=NTMAX):
    nt = int(rng.integers(ntmin, ntmax+1))
    mi = rng.integers(0, len(Xtr), bs)
    xb = np.empty((bs, nt, TILE, TILE, 2), 'float32')
    for b, m in enumerate(mi):
        ti = rng.choice(400, nt, replace=False)
        xb[b] = augment(Xtr[m][ti].astype('float32'), rng)
    return xb, Ytr[mi]

import sys; sys.path.insert(0, PKG)
import lowmem
tf = lowmem.setup_tf()
from tensorflow.keras import layers as L
SHORT_TEST = os.environ.get('SHORT_TEST','0')=='1' 

# ---- B-prime: warm start from run 2, freeze every normalization layer at
# its stored constants (fixed shift/rescale: identical in training and
# prediction, touches no level information at any scale) ----
# RADIO_STAGE2_INIT: network to start from (default: stage 1's aggregation_best.keras;
# set to aggregation_v3_best.keras to continue a previous stage-2 run)
INIT = os.environ.get('RADIO_STAGE2_INIT', 'aggregation_best.keras')
print('stage 2 starts from', INIT, flush=True)
model = tf.keras.models.load_model(f'{PKG}/{INIT}')
lowmem.no_xla(model)
n_bn = 0
for lyr in model.layers:
    if isinstance(lyr, tf.keras.layers.TimeDistributed):
        for sub in lyr.layer.layers:
            if isinstance(sub, tf.keras.layers.BatchNormalization):
                sub.trainable = False; n_bn += 1
print('frozen normalization layers:', n_bn, flush=True)
opt = tf.keras.optimizers.Adam(3e-4)
model.compile(optimizer=opt, loss='mse', jit_compile=False)
train_step = lowmem.make_train_step(model, opt)
plateau, plat_best = 0, np.inf

STEPS_PER_EPOCH, MAX_EPOCHS, PATIENCE = (100, 10, 99) if SHORT_TEST else (100, 400, 25)
# RADIO_MAX_EPOCHS=0: no training at all -- load the saved aggregation_v3_best.keras and only
# do the calibration and the test predictions (to finish a run that was interrupted).
MAX_EPOCHS = int(os.environ.get('RADIO_MAX_EPOCHS', MAX_EPOCHS))
if MAX_EPOCHS == 0: print('RADIO_MAX_EPOCHS=0: calibration and test predictions only', flush=True)
# RADIO_PATIENCE: epochs without a new best val before stopping (default 25)
PATIENCE = int(os.environ.get('RADIO_PATIENCE', PATIENCE))
SMOOTH = int(os.environ.get('RADIO_VAL_SMOOTH', '1'))
# RADIO_EMA=d (e.g. 0.998): keep an exponential moving average of the weights,
# updated every step; validation and the saved networks use the average.
EMA = float(os.environ.get('RADIO_EMA', '0'))
ema = [tf.Variable(v) for v in model.trainable_variables] if EMA else []
if EMA: print('weight averaging on, decay', EMA, flush=True)
vals = []
def val_loss():
    tot = 0.0
    for m in range(len(Xv)):
        p = lowmem.predict_map(model, Xv[m])
        tot += ((p-Yv[m])**2).mean()
    return tot/len(Xv)

best, best_ep, hist = np.inf, -1, []
brng = np.random.default_rng(11)
for ep in range(MAX_EPOCHS):
    te = time.time()
    tl = 0.0
    for s in range(STEPS_PER_EPOCH):
        xb, yb = make_batch(brng)
        tl += train_step(xb, yb)
        if EMA:
            for e, v in zip(ema, model.trainable_variables):
                e.assign(EMA*e + (1-EMA)*v)
    if EMA:                       # validate (and save) the averaged weights
        live = [v.numpy() for v in model.trainable_variables]
        for e, v in zip(ema, model.trainable_variables):
            v.assign(e)
    vl = val_loss()
    hist.append(dict(epoch=ep, train=float(tl/STEPS_PER_EPOCH), val=float(vl),
                     sec=time.time()-te))
    json.dump(hist, open(f'{PKG}/aggregation_v3_history.json', 'w'))   # history written every epoch
    print('ep %d: train %.4f val %.4f (%.0fs)' % (ep, tl/STEPS_PER_EPOCH, vl,
          time.time()-te), flush=True)
    # RADIO_VAL_SMOOTH=k: choose the kept epoch (and stop) on the mean val of the
    # last k epochs instead of a single noisy value (default 1 = original rule).
    vals.append(vl)
    crit = float(np.mean(vals[-SMOOTH:]))
    model.save(f'{PKG}/aggregation_v3_last.keras')       # always keep the latest too
    if crit < best:
        best, best_ep = crit, ep
        model.save(f'{PKG}/aggregation_v3_best.keras')
        if SMOOTH > 1:
            print('  kept (mean val of last %d epochs %.4f)' % (SMOOTH, crit), flush=True)
    elif ep - best_ep >= PATIENCE:
        print('early stop at ep %d (best ep %d)' % (ep, best_ep), flush=True)
        break
    if EMA:                       # back to the live weights for training
        for w, v in zip(live, model.trainable_variables):
            v.assign(w)
    if vl < plat_best:
        plat_best, plateau = vl, 0
    else:
        plateau += 1
        if plateau >= 8:
            lr = float(opt.learning_rate.numpy()) * 0.5
            opt.learning_rate.assign(lr)
            plateau, plat_best = 0, vl
            print('  lr -> %.1e' % lr, flush=True)
if hist:                                 # keep the saved history when nothing was trained
    json.dump(hist, open(f'{PKG}/aggregation_v3_history.json', 'w'))

model = tf.keras.models.load_model(f'{PKG}/aggregation_v3_best.keras')
lowmem.no_xla(model)
# per-bin affine calibration in log space, fitted on the validation maps
Pv = np.array([lowmem.predict_map(model, x) for x in Xv])
CAL = []
for b in range(10):
    A = np.vstack([Pv[:, b], np.ones(len(Pv))]).T
    CAL.append(np.linalg.lstsq(A, Yv[:, b], rcond=None)[0])
CAL = np.array(CAL)  # (10,2): slope, offset
np.save(f'{PKG}/calibration.npy', CAL)
del Xtr                                  # training images no longer needed
def apply_cal(p):
    return CAL[:, 0]*p + CAL[:, 1]
for name, idx in [('held-out', [i for i in TESTF if ok(i)]),
                  ('ROI', [i for i in range(300, 400) if ok(i)]),
                  ('alt', [100, 102])]:   # map 101 excluded: anomalous simulation
    Ys, P = [], []
    for i in idx:                      # one map in memory at a time
        x1, y1 = load_maps([i])
        Ys.append(y1[0])
        P.append(apply_cal(lowmem.predict_map(model, x1[0])))
    Ys, P = np.array(Ys), np.array(P)
    np.savez(f'{PKG}/agg_v3_preds_{name}.npz',
             y=np.exp(Ys)-1, pred=np.exp(P)-1, maps=idx)
    print('saved predictions:', name, flush=True)
print('DONE %.0f min' % ((time.time()-t0)/60), flush=True)
