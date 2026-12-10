"""
Memory-bounded training step for the aggregation network (for clusters).

Why the original scripts blow up on a cluster
---------------------------------------------
`model.train_on_batch` pushes a whole batch -- 4 maps x up to 400 tiles =
1600 tiles -- through the trunk in one go and keeps every intermediate
activation for the backward pass. That costs about 40 MB per tile, so a single
step needs up to ~64 GB (~36 GB on average). On an Apple-silicon Mac the OS
compresses memory and swaps to the SSD, so the run just slows down; on a
cluster the job's hard memory limit kills it (or the GPU runs out of memory).
On a GPU node Keras also switches XLA compilation on by default, and because
the number of tiles changes every step, XLA recompiles (and keeps) a new
program for almost every step.

A Keras bug this module also avoids
-----------------------------------
Inside a compiled function where the number of tiles varies (train_on_batch
does exactly that), Keras's TimeDistributed applies the trunk to only the
first <number of maps in the batch> tile positions -- with 4 maps per batch,
the first 4 tiles of each map's random subset -- instead of all of them
(checked with Keras 3.15.1 on TensorFlow 2.16.1 and 2.21.0). So with the
original train_on_batch step, every training step after the first averages
only 4 tiles per map, not 50-400. Prediction and evaluation are not affected
(fixed tile count). The chunked step below averages over ALL tiles drawn.

What this module does instead
-----------------------------
The network averages the 64 per-tile summaries before the head, so the
gradient of the loss with respect to every tile's summary is the same vector
g = dL/d(average) / n_tiles. The step is therefore done in two passes over
small chunks of tiles:

  pass 1  run the trunk chunk by chunk WITHOUT storing activations, average
          the summaries, run the head, get the head gradients and g;
  pass 2  re-run the trunk chunk by chunk, each time back-propagating
          sum(summary * g) for that chunk only, and add up the gradients.

Peak memory is one chunk's activations (50 tiles ~ 2 GB) instead of the
whole batch. The random dropout masks are made identical in the two passes
by saving and restoring the random-generator state, so the gradient is the
true gradient of the loss (checked against a direct computation to float
precision). Cost: one extra forward pass, roughly 1.3x the time per step.
predict_map() does the same for prediction on one whole map (validation loss,
calibration, test predictions): 400 tiles at once take ~3 GB, chunked ~1 GB,
with the same output.

Exactness relative to the original scripts
------------------------------------------
* Stage 2 (normalization frozen): the trunk processes each tile
  independently, so the chunked step is the exact gradient of the loss over
  all drawn tiles, whatever the chunk size.
* Stage 1 (normalization trained): Keras's TimeDistributed runs the trunk
  tile POSITION by tile position, i.e. on the j-th tile of each of the 4
  maps together, so in the original the normalization statistics come from
  4 tiles, one per map. The chunks here are ranges of tile positions across
  all maps, passed through that same TimeDistributed layer, so every
  normalization step sees exactly what it sees in the original (checked:
  identical loss and gradients to the full computation over all tiles,
  with frozen and with trained normalization, any chunk size). (An earlier
  version chunked one map at a time, which made the statistics per-map and
  broke stage 1.)

Environment variables (all optional)
------------------------------------
  TILE_CHUNK   tiles per chunk (default 50; 0 = original train_on_batch step,
               including the 4-tile Keras bug above)
  N_THREADS    CPU threads for TensorFlow (default: SLURM_CPUS_PER_TASK if
               set, else TensorFlow's own choice)
"""
import os
import numpy as np


def setup_tf():
    """Call BEFORE building/loading any model. Returns the tensorflow module."""
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
    import tensorflow as tf
    n = os.environ.get('N_THREADS') or os.environ.get('SLURM_CPUS_PER_TASK')
    if n:
        # TF otherwise sizes its thread pools (and their scratch buffers) from
        # every core on the node, not the cores the job was given.
        tf.config.threading.set_intra_op_parallelism_threads(int(n))
        tf.config.threading.set_inter_op_parallelism_threads(2)
    for g in tf.config.list_physical_devices('GPU'):
        # don't grab the whole GPU up front
        tf.config.experimental.set_memory_growth(g, True)
    print('lowmem: threads=%s, GPUs=%d, TILE_CHUNK=%d' %
          (n or 'auto', len(tf.config.list_physical_devices('GPU')),
           tile_chunk()), flush=True)
    return tf


def tile_chunk():
    return int(os.environ.get('TILE_CHUNK', '50'))


def no_xla(model):
    """Keras turns XLA on automatically on GPU machines (not on a Mac); with a
    different number of tiles every step it would recompile constantly."""
    model.jit_compile = False
    return model


class ChunkedStep:
    """Drop-in replacement for model.train_on_batch(xb, yb) with loss='mse'."""

    def __init__(self, model, optimizer, chunk):
        import tensorflow as tf
        self.tf, self.model, self.opt, self.chunk = tf, model, optimizer, chunk
        td = next(l for l in model.layers
                  if isinstance(l, tf.keras.layers.TimeDistributed))
        pool = next(k for k, l in enumerate(model.layers)
                    if isinstance(l, tf.keras.layers.GlobalAveragePooling1D))
        self.trunk = td.layer
        self.head = model.layers[pool+1:]
        self.vars = model.trainable_variables
        self.trunk_vars = self.trunk.trainable_variables
        self.head_vars = [v for l in self.head for v in l.trainable_variables]
        ids = {id(v) for v in self.trunk_vars + self.head_vars}
        assert ids == {id(v) for v in self.vars}, 'unexpected model layout'
        self.state = model.non_trainable_variables   # BN stats + RNG states

        trunk = self.trunk

        def run_td(x):
            # Same as TimeDistributed(trunk) -- the trunk applied to each tile
            # position separately, on the tiles of all maps at that position --
            # but over ALL positions. (Keras's TimeDistributed, inside a
            # compiled function with a varying number of tiles, maps over only
            # the first <number of maps> positions: a Keras bug.)
            xt = tf.transpose(x, [1, 0, 2, 3, 4])           # (positions, maps, ...)
            f = tf.vectorized_map(lambda xi: trunk(xi, training=True), xt)
            return tf.transpose(f, [1, 0, 2])                # (maps, positions, 64)

        @tf.function(reduce_retracing=True, jit_compile=False)
        def feats(x):
            # x: (maps, tile positions, 128, 128, 2) -> per-map sums (maps, 64)
            return tf.reduce_sum(run_td(x), axis=1)

        @tf.function(reduce_retracing=True, jit_compile=False)
        def chunk_grads(x, g):
            # g: (maps, 64), each map's gradient of the loss w.r.t. its average
            with tf.GradientTape() as tape:
                f = run_td(x)
                s = tf.reduce_sum(f * g[:, None, :])
            return tape.gradient(s, self.trunk_vars)

        self._feats, self._chunk_grads = feats, chunk_grads

    def _head(self, fbar):
        x = fbar
        for l in self.head:
            x = l(x, training=True)
        return x

    def __call__(self, xb, yb):
        tf = self.tf
        bs, nt = xb.shape[0], xb.shape[1]
        # Chunk along the tile-position axis, all maps together: the chunk
        # holds tile positions a..a+c of every map of the batch (c*bs ~ C
        # tiles), and goes through the same TimeDistributed layer as in the
        # original model.
        c = max(1, self.chunk // bs)
        cuts = [slice(a, a + c) for a in range(0, nt, c)]
        snap = [v.numpy() for v in self.state]

        # pass 1: per-map average summary, no activations kept
        fsum = 0.
        for sl in cuts:
            fsum = fsum + self._feats(xb[:, sl])
        fbar = fsum / nt
        with tf.GradientTape() as tape:
            tape.watch(fbar)
            p = self._head(fbar)
            loss = tf.reduce_mean(tf.square(p - yb))     # = Keras 'mse'
        gh = tape.gradient(loss, self.head_vars + [fbar])
        g_head, g_fbar = gh[:-1], gh[-1] / nt

        # pass 2: same random masks as pass 1, back-propagate chunk by chunk
        for v, s in zip(self.state, snap):
            v.assign(s)
        g_trunk = [tf.zeros_like(v) for v in self.trunk_vars]
        for sl in cuts:
            gc = self._chunk_grads(xb[:, sl], g_fbar)
            g_trunk = [t + (c_ if c_ is not None else 0.)
                       for t, c_ in zip(g_trunk, gc)]

        grads = {id(v): g for v, g in zip(self.trunk_vars, g_trunk)}
        grads.update({id(v): g for v, g in zip(self.head_vars, g_head)})
        self.opt.apply_gradients([(grads[id(v)], v) for v in self.vars])
        return float(loss)


def make_train_step(model, optimizer):
    """Returns step(xb, yb) -> loss. TILE_CHUNK=0 gives the original step."""
    C = tile_chunk()
    if C <= 0:
        return lambda xb, yb: float(model.train_on_batch(xb, yb))
    return ChunkedStep(model, optimizer, C)


def predict_map(model, tiles):
    """Same as model.predict(tiles[None], verbose=0)[0] for one map of shape
    (n_tiles, 128, 128, 2), but runs the trunk TILE_CHUNK tiles at a time
    (prediction mode, so the result is the same up to float rounding)."""
    import tensorflow as tf
    C = tile_chunk()
    if C <= 0:
        return model.predict(np.asarray(tiles, 'float32')[None], verbose=0)[0]
    key = id(model)
    if _PRED.get('key') != key:
        td = next(l for l in model.layers
                  if isinstance(l, tf.keras.layers.TimeDistributed))
        pool = next(k for k, l in enumerate(model.layers)
                    if isinstance(l, tf.keras.layers.GlobalAveragePooling1D))
        trunk, head = td.layer, model.layers[pool+1:]

        @tf.function(reduce_retracing=True, jit_compile=False)
        def fsum(x):
            return tf.reduce_sum(trunk(x, training=False), 0)

        def run_head(f):
            for l in head:
                f = l(f, training=False)
            return f
        _PRED.update(key=key, fsum=fsum, head=run_head)
    n = len(tiles)
    s = 0.
    for a in range(0, n, C):
        s = s + _PRED['fsum'](np.asarray(tiles[a:a+C], 'float32'))
    return np.array(_PRED['head'](s[None] / n))[0]


_PRED = {}
