# ORIGIN-Stitch V2: cross-architecture analytical stitching

## Question
Can adapters fitted without original training images connect independently trained CNNs with different widths and depths? Does transfer depend on the cut location? This is a data-free calibration study, not training an ORIGIN weight generator or discovering new task capabilities.

## Protocol
- scikit-learn digits (1,797 8×8 grayscale images), fixed stratified splits: 1,037 training, 310 calibration, 450 test. All models use the same split, with no test images in fitting.
- Three architectures: standard two-convolution CNN (8→12 channels), residual CNN (12→20, two residual blocks), depthwise CNN (10→16, depthwise and pointwise convolutions). All retain 8×8 spatial resolution. Three tasks: digit identity, parity, magnitude (<5 vs ≥5).
- Three independent initialization zoos, nine models each; each trained 20 epochs, Adam 0.003, batch 128. All models frozen afterward. Total 27 models, 2,494–26,650 parameters each.
- 54 directed cross-architecture pairs per zoo (162 total); early cut after first convolution, deep cut before classification head. Each cut has seven methods. 2,268 primary observations, not independent replicates.
- Affine 1×1 adapters: ridge regression on corresponding spatial activations, mean-centered with intercept, regularization 0.001 scaled by number of observations. 512 synthetic images per probe family: independent uniform pixels, interpolated 2×2 random grid, sparse random pixels, or mixed (128 of each and zeros). Real calibration: 310 separate images, no labels. Controls: rectangular identity and random matrix.
- Primary metric: mean classification accuracy across directed pairs (equal weight per task and architecture). Raw results record all pairs and intact destination accuracy.
- Exploratory extension after observing primary results: fit 3×3 convolutional adapters via the same ridge method on unfolded source features; deep cut only, uniform noise and real images. Same models, same evaluation split, 324 additional observations. This is not an independent confirmatory experiment.

## Results (percent, averaged over 3 zoos)

| Method | Early | Deep |
|---|---:|---:|
| Intact destination | 96.39 | 96.39 |
| Rectangular identity | 45.78 | 39.32 |
| Random | 39.89 | 39.12 |
| Uniform noise | 92.52 | 73.68 |
| Smooth noise | 90.70 | 65.76 |
| Sparse noise | 88.76 | 69.66 |
| Mixed synthetic | 92.58 | 72.69 |
| Real calibration | 93.34 | 77.01 |

Deep spatial extension: 3×3 uniform noise 86.914%; 3×3 real calibration 90.978%. Deep uniform 1×1 scores 79.35% for same task, 70.85% for different task; corresponding 3×3 results 90.412% and 85.165%. 3×3 adapters use 1,740–2,900 parameters versus 204–340 for 1×1. Thus capacity and spatial context are confounded. The 3×3 gain over deep 1×1 uniform noise is 13.23 percentage points. Not a demonstrated learned ORIGIN advantage.

## Execution
CPU-only PyTorch 2.10.0, one torch thread. Primary runs 61.66 seconds summed; exploratory extension 26.32 seconds summed. No paid compute. Four unit tests passed, including exact split reconstruction, affine recovery, unequal-width stitching, and patch center indexing. No physical GTX 1660 Ti benchmark. All checkpoints are local, generated in this experiment.

## Reproduce
Python dependencies: torch, numpy, scikit-learn. From this directory:

```
python -m unittest -v
python run.py 0
python run.py 1
python run.py 2
python spatial.py 0
python spatial.py 1
python spatial.py 2
```

Primary data `zoo_*.json` and source weights `zoo_*.pt`; spatial results `spatial_*.json`. CPU only by design. No original images used during synthetic adapter fitting, but source networks were conventionally trained on the dataset. Analytical fitting uses activation responses and is not strict raw-weight-only inference. No target labels or gradient updates in adapter fitting. The destination head already knows its task. No claim of new architecture invention, held-out task acquisition, cross-modality transfer, or performance on real-world detectors. All zoos share the same image split and only three initializations; observations share models and examples, so pair-level iid confidence intervals are inappropriate. Real calibration is a reference, not a theoretical upper bound. Synthetic and real calibration have different sample counts. A fresh benchmark with resolution mismatch, capacity-matched adapters, separate data lineages and held-out tasks is needed before scaling.


**Archive note:** Any mentioned generated checkpoints, binary arrays or execution logs are outputs of the historical scripts and are not included. Regenerate as necessary using the source code.
