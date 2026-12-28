# MBFN

PyTorch reference implementation of the Multi-Scale Behavior-Aware Fusion Network
for vessel type classification from AIS trajectories.

This revision follows the manuscript diagrams and Algorithm 1. It changes the
attention function and normalization order relative to revision 9cd986d.
Train fresh weights. Older experiments with direct 12-channel convolutions
or an additional raw-input attention scorer are incompatible. The original
datasets, vessel split manifests and weights are not distributed. Synthetic
checks verify the implementation only. Published scores have not been
reproduced with this revision.

## Run

Use Python 3.10+ and install NumPy, pandas and PyTorch (tested with PyTorch 2.7.1).
Run from this directory. The original extensionless Python filenames are retained.

~~~sh
python -m pip install numpy pandas torch
python "train and test"
python test_mbfn.py
python "train and test" main.csv --seed 1234 --save main.pt
python "train and test" independent.csv --independent --save independent.pt
~~~

Supply one cleaned trajectory per vessel in a CSV with columns
`vessel_id,timestamp,lat,lon,sog,cog,label`. Use numeric seconds, geographic
degrees, knots and COG in [0,360). Labels in order are 0 dry bulk carrier,
1 oil tanker, 2 fishing vessel, 3 container ship. Apply source-specific
speed, position and time-gap quality controls before import. The reader
drops incomplete rows and exact duplicates, sorts each track, and rejects
conflicting timestamps and inconsistent labels.

## Implementation map

- **utils** computes relative positions, normalized speed, sine/cosine of COG,
  elapsed time, great-circle distance, speed difference, circular absolute
  course change, acceleration and two speed indicators. First differences
  start at zero. Time and distance use log scaling capped at 86400 s and
  200 nmi. Speed, speed difference, turn and acceleration scales are
  25 kn, 25 kn, 180 degrees and 20 kn/h. Uniform index sampling or zero
  padding yields 256 x 12 and a validity mask.
- Statistics use all observed points before resampling. The 68 entries are
  15 base statistics, 10 interactions, 15 persistence measures, 14 distribution
  measures and 14 transition measures. Speed bins in kn are [0,1), [1,5),
  [5,10] and (10,infinity). Incoming time and distance belong to the current
  point. Turn proportions use N and transitions use N-1 (zero for a singleton).
- **model** implements Figs. 2–7. Projection 12 → 64 precedes parallel
  kernels 3/7/15 (96 channels each), 288 → 192 compression, residual addition
  and channel gating. The Transformer uses three post-norm layers, four
  heads and a 384-wide feed-forward network. Fig. 4 scores encoded states
  with 192 → 96 → 1 and Tanh between layers. Masked sigmoid weights give
  a weighted sum. Concatenating this with masked mean and max gives
  576 → 160 → 128. The statistics branch uses 68 → 128 → 160 → 128.
  The gate mixes the two vectors elementwise as g*Fd + (1-g)*Fs.
  Classification uses 128 → 96 → 4, dropout 0.25 and argmax.
  Pass `return_details=True` to obtain attention, gate, branch and fused vectors.
- **train and test** splits vessel IDs within each class with fixed seed 42.
  Main split 70/15/15 gives 630/135/135 per 900. Independent training starts
  from scratch with 491/54/55 per 600. Only training data fit median
  imputation and standardization. AdamW uses lr 0.0006, weight decay 0.0001,
  cosine annealing, batch 64 and up to 45 epochs. Weighted cross-entropy
  uses label smoothing 0.03. Restore the best validation score
  (0.8 macro-F1 + 0.2 oil tanker F1) before testing. Checkpoints include
  model parameters, preprocessing statistics, best epoch and training seed.

Implementation choices where the paper does not fully specify details include
the sigmoid pooling reduction, convolutional normalization and dropout,
class weights [1, 1.1, 1, 1], gradient clipping at 5, minimum lr 0.00001
and patience of 10 epochs. Input vessel ordering and random seeds affect
the exact split and results.

## Additional evaluations

~~~sh
python "train and test" main.csv --missing 0.3
python "train and test" main.csv --test-prefix 0.25
python "train and test" main.csv --prefix 0.10
python "train and test" main.csv --review --unknown other.csv
~~~

Each invocation trains a fresh model. Missing points and test prefixes
affect only test tracks. Early recognition (`--prefix`) rebuilds features
for all splits before training. Repeat with seeds 42, 2024, 2025, 3407 and
1234 to assess variability.

Review uses the mean Euclidean distance to seven training fused vectors.
Thresholds use the nearest-rank 98th percentile within each predicted
validation class. A score strictly above its threshold triggers review.
All classes need validation predictions. The optional unknown CSV has
the same columns except label and must contain only disjoint unseen vessels.
It never participates in fitting or calibration. No fixed paper thresholds
or performance values are used. This repository covers MBFN and its
evaluation, excluding baseline model implementations and plotting scripts.
