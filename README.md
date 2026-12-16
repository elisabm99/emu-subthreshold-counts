# Sub-threshold source counts from EMU images

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25262685.svg)](https://doi.org/10.5281/zenodo.25262685)

Companion code for *Measuring sub-threshold source counts in EMU maps with
convolutional neural networks* (Thakore, Todarello, Regis, Scaffidi, Taoso,
Bahr-Kalus), which measures the differential radio source counts below the
detection threshold directly from survey images.

A convolutional trunk summarizes each 256x256-pixel tile of a 25 deg^2 map
into 64 numbers; the summaries of all 400 tiles are averaged, and a single
head turns the average into the counts in ten flux bins (1-100 uJy). Three
interchangeable heads: a point estimator (ridge regression on the averaged
summaries), the dense head trained with the trunk, and a Gaussian posterior
head that returns a mean and a covariance per map.

## Contents

| file | role |
|---|---|
| `train_stage1_scratch_cluster.py` | stage 1: train the network from scratch |
| `train_stage2_freeze_norm_cluster.py` | stage 2: continue with the normalization layers frozen |
| `cache_tile_features.py` | one trunk pass over all maps -> cached per-tile summaries |
| `run_head.py` | the three heads: evaluation and predictions from the cached summaries |
| `linear_fit_baseline.py` | the linear fit on pixel histograms (the paper's baseline) |
| `lowmem.py` | memory-bounded training steps for cluster GPUs |
| `make_paper_figures.py` | the paper's figures from the saved predictions |

The trained weights are not in the repository; they are attached to
[release v1.0.0](https://github.com/elisabm99/emu-subthreshold-counts/releases/tag/v1.0.0),
which is archived with code at DOI
[10.5281/zenodo.25262685](https://doi.org/10.5281/zenodo.25262685).

## Data

The simulated maps are not included. The scripts expect, under a data root
(the repository's parent directory, or `RADIO_DATA`):

    images/   image.i.simulation.<i>.restored.fits, residual.i.simulation.<i>.fits
    npzs/     allfluxes_<i>.npz (source catalogs), histograms_1.npz (bin edges)

Folder names, tile size, input normalization and training settings are
configurable through `RADIO_*` environment variables, documented at the top
of each script. The settings used in the paper are the script defaults
except where the paper states otherwise.

## Run order

    python3 train_stage1_scratch_cluster.py
    python3 train_stage2_freeze_norm_cluster.py
    python3 cache_tile_features.py
    python3 run_head.py linear      # point estimates (the paper's estimator)
    python3 run_head.py posterior   # per-map Gaussian posterior and coverage
    python3 linear_fit_baseline.py  # the baseline

To use the released weights without retraining, place them in the repository
folder and start from `cache_tile_features.py` (or from `run_head.py`, with
the released summary cache).

## Environment

Python 3, TensorFlow/Keras 3, numpy, astropy, scikit-learn.
