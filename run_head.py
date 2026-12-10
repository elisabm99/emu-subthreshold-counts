"""
The three heads of the aggregation network, selectable, all reading the same
cached per-tile summaries (tile_features.npz, made by cache_tile_features.py).
Nothing here touches the images.

    python3 run_head.py trained     # the head trained with the trunk
    python3 run_head.py linear      # the linear fitted head (adopted point estimator)
    python3 run_head.py posterior   # the posterior head (simulation-based inference)

Each head predicts the 10 log counts per map (the posterior head predicts a
full Gaussian distribution over them) and is evaluated on the three test sets
with the log error metric of the note. Predictions are saved to
head_<name>_preds_<set>.npz in this folder; the posterior head additionally
saves the predicted covariance and prints coverage. The trained and linear
heads verify themselves against the shipped reference predictions
(agg_v3_preds_*.npz, final_preds_*.npz) and stop if they cannot reproduce them.

Reproducibility notes for retraining on other simulations:
  - rerun cache_tile_features.py first (only image paths / tile grid change);
  - the map lists below define training family and test sets;
  - 'trained' needs the saved network; 'linear' and 'posterior' need only the
    cache and the catalogs;
  - the posterior head is fully seeded: rerunning reproduces it exactly
    (delete posterior_head_*.weights.h5 to retrain).
"""
import numpy as np, os, sys, json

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
HEAD = sys.argv[1] if len(sys.argv) > 1 else 'linear'
# After retraining, the built-in checks against the SHIPPED network's reference
# predictions no longer apply: set RADIO_SKIP_CHECKS=1 to skip them.
CHECK = os.environ.get('RADIO_SKIP_CHECKS', '0') != '1'
assert HEAD in ('trained', 'linear', 'posterior')

BINS = np.load(f'{LAB}/histograms_1.npz')['bins_edges'] if LABFMT == 'catalogs' else None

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

HELD = [5, 6, 17, 18, 25, 26, 41, 42, 51, 52]
TESTF = HELD + [200+j for j in HELD]
TR = [i for i in list(range(65))+list(range(200, 257)) if i not in TESTF]
ok = lambda i: (os.path.exists(LABFILE(i)) and os.path.getsize(LABFILE(i)) > 0)
TR = [i for i in TR if ok(i)]

Fc = np.load(f'{PKG}/tile_features.npz')
F = {int(k[2:]): Fc[k] for k in Fc.files}        # per map: (400, 64)
TR = [i for i in TR if i in F]                   # maps skipped by cache_tile_features (wrong size) are skipped here too
Fbar = {i: F[i].mean(0) for i in F}              # map-averaged summary
Y = {i: np.log(tile_labels(i).mean(0)+1) for i in F}   # log counts per map

SETS = [('held-out', [i for i in TESTF if ok(i) and i in F]),
        ('ROI', [i for i in range(300, 400) if i in F]),
        ('alt', [100, 102])]      # map 101 excluded: anomalous simulation
                                  # (bright end at 0.57x T-RECS, generating
                                  # expression lost; see baselines/report.md)
le = lambda p, t: np.sqrt(((p-t)**2).mean(0))    # log error

# ------------------------------------------------------------------ trained
if HEAD == 'trained':
    import tensorflow as tf
    model = tf.keras.models.load_model(f'{PKG}/aggregation_v3_best.keras')
    # The layers after the tile average: Dense(64) -> LeakyReLU -> Dense(10).
    # Applying them to the averaged summary equals running the full network,
    # because the pooling layer IS the average (verified against the saved
    # full-network predictions below).
    pool = next(k for k, l in enumerate(model.layers)
                if isinstance(l, tf.keras.layers.GlobalAveragePooling1D))
    def raw(idx):
        x = np.array([Fbar[i] for i in idx], 'float32')
        for l in model.layers[pool+1:]:
            x = l(x)
        return np.array(x)
    # The adopted trained-head readout includes the per-bin affine
    # calibration in log space, fitted on the 10 validation maps of the
    # training run (same split, seed 7).
    rng = np.random.default_rng(7)
    # RADIO_NVAL: number of validation maps (default 10). Above 10, the original 10
    # plus extra ones drawn with a second seed, i.e. a superset of the original split.
    NVAL = int(os.environ.get('RADIO_NVAL', '10'))
    VAL = sorted(rng.choice(TR, 10, replace=False).tolist())
    if NVAL > 10:
        _rest = [i for i in TR if i not in VAL]
        VAL = sorted(VAL + np.random.default_rng(8).choice(_rest, NVAL-10, replace=False).tolist())
    rv, tv = raw(VAL), np.array([Y[i] for i in VAL])
    cal = [np.polyfit(rv[:, b], tv[:, b], 1) for b in range(10)]
    predict = lambda idx: np.stack([np.polyval(cal[b], raw(idx)[:, b])
                                    for b in range(10)], axis=1)
    for name, idx in SETS:
        ref = np.load(f'{PKG}/agg_v3_preds_{name}.npz')
        rows = [list(ref['maps']).index(i) for i in idx]
        assert (not CHECK) or np.allclose(np.exp(predict(idx))-1, ref['pred'][rows], rtol=1e-3), \
            f'trained head does not reproduce saved network predictions ({name})'
    if CHECK: print('trained head reproduces the saved calibrated network predictions')

# ------------------------------------------------------------------- linear
if HEAD == 'linear':
    from sklearn.linear_model import RidgeCV
    Ftr = np.array([Fbar[i] for i in TR]); Ytr = np.array([Y[i] for i in TR])
    mu, sd = Ftr.mean(0), Ftr.std(0)+1e-9
    r = RidgeCV(alphas=np.logspace(-4, 3, 15))
    r.fit((Ftr-mu)/sd, Ytr)
    # for prediction outside this script (predict_emu with HEAD = 'linear'):
    # log(1+N) = ((fbar - mu)/sd) @ coef.T + intercept
    _zt = (Ftr-mu)/sd
    np.savez(f'{PKG}/linear_head.npz', coef=r.coef_, intercept=r.intercept_, mu=mu, sd=sd,
             alpha=r.alpha_, train_maps=np.array(TR),
             zmax_train=np.abs(_zt).max(1), zrms_train=np.sqrt((_zt**2).mean(1)))
    print('saved', f'{PKG}/linear_head.npz', flush=True)
    predict = lambda idx: r.predict((np.array([Fbar[i] for i in idx])-mu)/sd)
    for name, idx in SETS:
        if not (CHECK and os.path.exists(f'{PKG}/final_preds_{name}.npz')):
            continue                     # no reference predictions for a retrained network
        ref = np.load(f'{PKG}/final_preds_{name}.npz')
        rows = [list(ref['maps']).index(i) for i in idx]
        # rtol accommodates float32 summation order in the tile average
        # (verified: the fit itself reproduces final_preds exactly when fed
        # the identical averaged features)
        assert (not CHECK) or np.allclose(np.exp(predict(idx))-1, ref['pred'][rows], rtol=1e-3), \
            f'linear head does not reproduce final_preds ({name})'
    if CHECK: print('linear head reproduces final_preds (up to float32 averaging order)')

# ---------------------------------------------------------------- posterior
if HEAD == 'posterior':
    # Gaussian posterior head: a small network maps the averaged summary to a
    # mean vector (10) and the Cholesky factor of a covariance (55), trained
    # with the negative log probability of the true log counts. Training
    # pairs: random tile subsets of the cached rows (the subset augmentation,
    # now free). Early stopping on the 10 validation maps of the training
    # runs (same split, seed 7). Five members with different seeds are
    # trained and their Gaussians merged (mixture moments); a per-bin
    # variance rescaling pooled over the training-family maps calibrates the
    # merged widths.
    #
    # Two safeguards against the mean-collapse failure mode (a constant mean
    # hidden behind a covariance stretched along the all-bins-together
    # direction, which games the probability loss):
    #   (a) targets are standardized per bin, so the zero-initialized network
    #       starts as the honest zero-information posterior (prior mean,
    #       prior width) instead of far outside the target range;
    #   (b) the mean is trained FIRST, alone, with squared error (nothing to
    #       hide behind); the covariance joins only afterward, at a lower
    #       learning rate with gradient clipping.
    import tensorflow as tf
    from tensorflow.keras import layers as L

    rng = np.random.default_rng(7)               # same split as training runs
    # RADIO_NVAL: number of validation maps (default 10). Above 10, the original 10
    # plus extra ones drawn with a second seed, i.e. a superset of the original split.
    NVAL = int(os.environ.get('RADIO_NVAL', '10'))
    VAL = sorted(rng.choice(TR, 10, replace=False).tolist())
    if NVAL > 10:
        _rest = [i for i in TR if i not in VAL]
        VAL = sorted(VAL + np.random.default_rng(8).choice(_rest, NVAL-10, replace=False).tolist())
    TRN = [i for i in TR if i not in VAL]

    Ftr = np.array([Fbar[i] for i in TRN])
    mu, sd = Ftr.mean(0), Ftr.std(0)+1e-9
    norm = lambda f: (f-mu)/sd
    Ytr_maps = np.array([Y[i] for i in TRN])
    Ym, Ys = Ytr_maps.mean(0), Ytr_maps.std(0)+1e-9   # target standardization

    NB, NENS = 10, 5
    ntri = NB*(NB+1)//2
    # index map: entry (i,j) of the lower-triangular matrix <- position in
    # the flat output; upper triangle points at an appended zero
    tril_map = np.full((NB, NB), ntri, int)
    tril_map[np.tril_indices(NB)] = np.arange(ntri)

    def unpack(out):
        mean, tri = out[:, :NB], out[:, NB:]
        tri0 = tf.concat([tri, tf.zeros_like(tri[:, :1])], axis=1)
        Lm = tf.reshape(tf.gather(tri0, tril_map.reshape(-1), axis=1),
                        (-1, NB, NB))
        diag = tf.linalg.diag_part(Lm)
        Lm = tf.linalg.set_diag(Lm, tf.nn.softplus(diag)+1e-3)
        return mean, Lm                          # covariance = L L^T

    def nll(ytrue, out):
        mean, Lm = unpack(out)
        z = tf.linalg.triangular_solve(Lm, (ytrue-mean)[..., None])[..., 0]
        return 0.5*tf.reduce_sum(z**2, -1) \
            + tf.reduce_sum(tf.math.log(tf.linalg.diag_part(Lm)), -1)

    def make_pairs(maps, n_per_map, rng):
        X, T = [], []
        for i in maps:
            for _ in range(n_per_map):
                nt = int(rng.integers(50, 401))
                rows = F[i][rng.choice(400, nt, replace=False)]
                X.append(norm(rows.mean(0))); T.append((Y[i]-Ym)/Ys)
        return np.array(X, 'float32'), np.array(T, 'float32')

    Xv = np.array([norm(Fbar[i]) for i in VAL], 'float32')
    Tv = np.array([(Y[i]-Ym)/Ys for i in VAL], 'float32')

    def build_net():
        inp = L.Input((64,))
        hh = L.Dense(128)(inp); hh = L.LeakyReLU(0.1)(hh)
        hh = L.Dense(128)(hh); hh = L.LeakyReLU(0.1)(hh)
        mean = L.Dense(NB)(hh)
        tri = L.Dense(ntri, kernel_initializer='zeros',
                      bias_initializer='zeros')(hh)
        return tf.keras.Model(inp, L.Concatenate()([mean, tri])), inp, mean

    def train_member(s):
        tf.keras.utils.set_random_seed(1000+s)   # pins init: reproducible
        net, inp, mean = build_net()
        brng = np.random.default_rng(11+s)

        # phase 1: mean only, squared error, covariance untouched
        net_mean = tf.keras.Model(inp, mean)     # shares layers with net
        net_mean.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss='mse',
                         jit_compile=False)   # no XLA (needs ptxas on GPU nodes)
        best, best_ep, bw = np.inf, -1, None
        for ep in range(200):
            Xb, Tb = make_pairs(TRN, 8, brng)
            net_mean.fit(Xb, Tb, batch_size=64, epochs=1, verbose=0)
            vl = float(net_mean.evaluate(Xv, Tv, verbose=0))
            if vl < best:
                best, best_ep = vl, ep
                bw = [w.copy() for w in net.get_weights()]
            elif ep - best_ep >= 15:
                break
        net.set_weights(bw)
        msg = 'member %d: mean phase val MSE %.3f (ep %d)' % (s, best, best_ep)

        # phase 2: joint probability loss, gentle
        net.compile(optimizer=tf.keras.optimizers.Adam(3e-4, clipnorm=1.0),
                    loss=nll, jit_compile=False)
        best, best_ep, bw = np.inf, -1, None
        for ep in range(400):
            Xb, Tb = make_pairs(TRN, 8, brng)
            net.fit(Xb, Tb, batch_size=64, epochs=1, verbose=0)
            vl = float(net.evaluate(Xv, Tv, verbose=0))
            if vl < best:
                best, best_ep = vl, ep
                bw = [w.copy() for w in net.get_weights()]
            elif ep - best_ep >= 30:
                break
        net.set_weights(bw)
        net.save_weights(f'{PKG}/posterior_head_{s}.weights.h5')
        print(msg + '; NLL phase val %.3f (ep %d)' % (best, best_ep),
              flush=True)
        return net

    WFILES = [f'{PKG}/posterior_head_{s}.weights.h5' for s in range(NENS)]
    if all(os.path.exists(f) for f in WFILES):
        print('LOADING existing member weights (delete '
              f'{PKG}/posterior_head_*.weights.h5 to retrain)', flush=True)
        members = []
        for f in WFILES:
            net, _, _ = build_net()
            net.load_weights(f)
            members.append(net)
    else:
        members = [train_member(s) for s in range(NENS)]

    def moments(idx):
        """Merged posterior mean and covariance in log-count space."""
        X = np.array([norm(Fbar[i]) for i in idx], 'float32')
        ms, cs = [], []
        for net in members:
            mean, Lm = unpack(net(X))
            ms.append(np.array(mean))
            cs.append(np.array(tf.matmul(Lm, Lm, transpose_b=True)))
        ms, cs = np.array(ms), np.array(cs)
        m = ms.mean(0)
        dev = ms - m[None]                       # member spread -> covariance
        c = cs.mean(0) + np.einsum('kni,knj->nij', dev, dev)/NENS
        return m*Ys + Ym, c*Ys[None, :, None]*Ys[None, None, :]

    # Per-bin variance rescaling. Fitted on the 10 validation maps alone it
    # is noisy; the adopted scale pools all 102 training-family maps. The two
    # estimates are printed side by side: if the pooled one were much smaller
    # (the network fitting its own training maps too well), pooling would be
    # invalid -- inspect before trusting.
    def zscores(idx):
        m, c = moments(idx)
        yt = np.array([Y[i] for i in idx])
        return (yt-m)/np.sqrt(np.diagonal(c, axis1=1, axis2=2))
    scale_val = np.sqrt((zscores(VAL)**2).mean(0))
    scale = np.sqrt((zscores(TR)**2).mean(0))
    print('calibration scale, 10 val maps :', np.round(scale_val, 2), flush=True)
    print('calibration scale, all 102 maps:', np.round(scale, 2), flush=True)
    # for prediction outside this script (predict_emu with HEAD = 'posterior')
    np.savez(f'{PKG}/posterior_head_norm.npz', mu=mu, sd=sd, Ym=Ym, Ys=Ys, scale=scale,
             scale_val=scale_val, train_maps=np.array(TRN), val_maps=np.array(VAL))
    print('saved', f'{PKG}/posterior_head_norm.npz', flush=True)

    for name, idx in SETS:
        m, c = moments(idx)
        sig = np.sqrt(np.diagonal(c, axis1=1, axis2=2))*scale
        yt = np.array([Y[i] for i in idx])
        np.savez(f'{PKG}/head_posterior_preds_{name}.npz',
                 y=np.exp(yt)-1, pred=np.exp(m)-1, mean_log=m,
                 cov_log=c*scale[None, :, None]*scale[None, None, :],
                 sigma_log=sig, maps=idx)
        cov68 = (np.abs(yt-m) < sig).mean(0)
        print('%s: factor err %s' % (name, np.round(le(m, yt), 2)), flush=True)
        print('%s: 68%% coverage per bin %s' % (name, np.round(cov68, 2)),
              flush=True)

# --------------------------------------------------- common evaluation table
if HEAD in ('trained', 'linear'):
    for name, idx in SETS:
        p = predict(idx); yt = np.array([Y[i] for i in idx])
        np.savez(f'{PKG}/head_{HEAD}_preds_{name}.npz',
                 y=np.exp(yt)-1, pred=np.exp(p)-1, maps=idx)
        print('%s: factor err %s' % (name, np.round(le(p, yt), 2)), flush=True)
print('DONE', flush=True)
