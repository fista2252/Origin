# Exp 49: exp 09 donor compiler on real data (sklearn digits)

## Question
Does the exp 09 support-labelled donor compiler result (frozen donors + 1-3 donor multilinear head chosen by
support LOO) transfer from synthetic functions to real data? Donors are 12 small frozen MLPs trained on half of
sklearn `load_digits` (10 one-vs-rest digit classifiers + 2 pixel-derived scalars, `top` ink fraction and
left/right `asym`). Targets are new composite tasks on the other, disjoint half of the images (`set2`, `set3`
membership/OR, `weighted3` signed digit scores, `gated` = digit-set x pixel-scalar interaction) with 32 or 64
labelled support points. Full design and gate: `PROTOCOL.md` (written before any score).

Registry check: no previous row runs the exp 09 compiler on real data (exp 13/14/23/24/33 use digits for other
methods), so this is new as specified. It is not strict H1: the targets use 32/64 labels.

## What ran
- `python run.py` (primary, pre-registered; donor response for digit donors = sigmoid probability) -> `results.csv`
  (3,600 rows), `donor_diagnostics.json`; `python analyze.py` -> `summary.json`, `analyze.log`.
- `RESPONSE=logit python run.py` (post-hoc exploratory, see Deviations) -> `results_logit.csv`,
  `donor_diagnostics_logit.json`, `run_logit.log`; `python analyze.py logit` -> `summary_logit.json`, `analyze_logit.log`.
- `table.md`: the tables below, generated from the two summaries.
- Python 3.13.15, torch 2.14.1+cu126 (run on CPU, CUDA hidden, 1 thread), numpy 2.5.5, scikit-learn 1.10.0,
  scipy 1.18.1. `compiler.candidates/solve/predict` and `benchmark.kernel_fit` are imported unchanged from
  `experiments/09_donor_compiler`. Wall time about 16 min (primary) and 11 min (logit) on a shared 4-core PC.
- 5 seeds (0-4) x 4 families x 12 tasks x 2 support sizes = 480 episodes per method. The seed is the unit.

Donor quality on the held-out TARGET pool (all seeds): trained digit donors median AUC 0.997-0.999, trained
scalar donors NMSE 0.0003-0.0005; random and unrelated (pixel-permuted) donors are at chance (AUC 0.33-0.62,
scalar NMSE 1.0-4.4). See `donor_diagnostics.json`.

## Result: pre-registered gate = FAIL

### primary (pre-registered, probability responses): gate = FAIL

| seed | n | trained_compiler | exact (privileged) | random_compiler | unrelated_compiler | pixel_ridge | pixel_logistic | pixel_rbf | support_mlp | exact-group rate |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 32 | 3.413 | 0.001012 | 0.9404 | 0.9949 | 0.7456 | 0.6849 | 0.6154 | 0.5694 | 0.29 |
| 0 | 64 | 4355 | 1.377e-06 | 0.9218 | 0.9527 | 0.5181 | 0.4967 | 0.3976 | 0.4074 | 0.58 |
| 1 | 32 | 0.6699 | 2.27e-06 | 0.9642 | 1.021 | 0.6444 | 0.6448 | 0.5665 | 0.6292 | 0.38 |
| 1 | 64 | 53.9 | 1.477e-06 | 0.9031 | 0.9792 | 0.5202 | 0.4988 | 0.3925 | 0.4704 | 0.62 |
| 2 | 32 | 6.392 | 0.1423 | 0.9671 | 1.033 | 0.6774 | 0.6498 | 0.6243 | 0.6386 | 0.23 |
| 2 | 64 | 48.27 | 1.495e-06 | 0.8816 | 0.9757 | 0.5228 | 0.5086 | 0.4013 | 0.4767 | 0.50 |
| 3 | 32 | 402.5 | 1.841e-06 | 0.9804 | 1.116 | 0.661 | 0.612 | 0.5806 | 0.6155 | 0.46 |
| 3 | 64 | 697.7 | 1.381e-06 | 0.8915 | 0.9713 | 0.4734 | 0.4887 | 0.3768 | 0.402 | 0.65 |
| 4 | 32 | 218.6 | 0.01707 | 0.9528 | 1.013 | 0.6105 | 0.6067 | 0.5111 | 0.5946 | 0.29 |
| 4 | 64 | 416.6 | 1.485e-06 | 0.9038 | 0.9891 | 0.4957 | 0.4848 | 0.3584 | 0.439 | 0.58 |

Median paired delta (baseline NMSE - trained_compiler NMSE; >0 = compiler better), wins/episodes:

| seed | n | random_compiler | unrelated_compiler | pixel_ridge | pixel_logistic | pixel_rbf | support_mlp |
|---|---|---|---|---|---|---|---|
| 0 | 32 | -2.509 (21/48) | -2.517 (21/48) | -2.552 (17/48) | -2.854 (7/24) | -2.848 (16/48) | -2.849 (16/48) |
| 0 | 64 | -4354 (10/48) | -4214 (11/48) | -4354 (10/48) | -1.595e+04 (3/24) | -4354 (10/48) | -4354 (10/48) |
| 1 | 32 | 0.2254 (26/48) | 0.4528 (30/48) | -0.04695 (23/48) | -1.502 (9/24) | -0.06429 (23/48) | -0.06844 (22/48) |
| 1 | 64 | -53.01 (19/48) | -17.25 (20/48) | -53.61 (15/48) | -454.9 (6/24) | -53.58 (13/48) | -53.66 (15/48) |
| 2 | 32 | -5.41 (22/48) | 0.1391 (25/48) | -5.601 (16/48) | -31.97 (6/24) | -5.793 (14/48) | -5.763 (16/48) |
| 2 | 64 | -47.35 (17/48) | -47.32 (19/48) | -47.92 (14/48) | -99.42 (6/24) | -47.96 (12/48) | -47.91 (14/48) |
| 3 | 32 | -401.6 (18/48) | -0.07325 (23/48) | -401.8 (16/48) | -17.87 (7/24) | -402.1 (14/48) | -401.9 (14/48) |
| 3 | 64 | -696.9 (14/48) | -34.09 (17/48) | -697.3 (11/48) | -1075 (3/24) | -697.4 (10/48) | -697.3 (7/48) |
| 4 | 32 | -217.8 (20/48) | -99.93 (21/48) | -218.1 (17/48) | -2525 (6/24) | -218.1 (15/48) | -218 (16/48) |
| 4 | 64 | -415.8 (13/48) | -276.3 (15/48) | -416.1 (10/48) | -9166 (2/24) | -416.2 (10/48) | -416.1 (10/48) |

### exploratory (post-hoc, clipped-logit responses): gate = PASS

| seed | n | trained_compiler | exact (privileged) | random_compiler | unrelated_compiler | pixel_ridge | pixel_logistic | pixel_rbf | support_mlp | exact-group rate |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 32 | 0.3555 | 0.001012 | 0.9803 | 0.9942 | 0.7456 | 0.6849 | 0.6154 | 0.5694 | 0.38 |
| 0 | 64 | 0.1227 | 1.377e-06 | 0.8849 | 0.9298 | 0.5181 | 0.4967 | 0.3976 | 0.4074 | 0.83 |
| 1 | 32 | 0.1797 | 2.27e-06 | 0.9742 | 1.014 | 0.6444 | 0.6448 | 0.5665 | 0.6292 | 0.42 |
| 1 | 64 | 0.1067 | 1.477e-06 | 0.8698 | 0.9581 | 0.5202 | 0.4988 | 0.3925 | 0.4704 | 0.79 |
| 2 | 32 | 0.4138 | 0.1423 | 0.981 | 1.014 | 0.6774 | 0.6498 | 0.6243 | 0.6386 | 0.35 |
| 2 | 64 | 0.1436 | 1.495e-06 | 0.8816 | 0.9584 | 0.5228 | 0.5086 | 0.4013 | 0.4767 | 0.75 |
| 3 | 32 | 0.1326 | 1.841e-06 | 0.9757 | 1.005 | 0.661 | 0.612 | 0.5806 | 0.6155 | 0.58 |
| 3 | 64 | 0.1058 | 1.381e-06 | 0.8576 | 0.9599 | 0.4734 | 0.4887 | 0.3768 | 0.402 | 0.88 |
| 4 | 32 | 0.167 | 0.01707 | 1.02 | 0.9757 | 0.6105 | 0.6067 | 0.5111 | 0.5946 | 0.35 |
| 4 | 64 | 0.1038 | 1.485e-06 | 0.9083 | 0.9505 | 0.4957 | 0.4848 | 0.3584 | 0.439 | 0.71 |

Median paired delta (baseline NMSE - trained_compiler NMSE; >0 = compiler better), wins/episodes:

| seed | n | random_compiler | unrelated_compiler | pixel_ridge | pixel_logistic | pixel_rbf | support_mlp |
|---|---|---|---|---|---|---|---|
| 0 | 32 | 0.594 (45/48) | 0.6033 (46/48) | 0.2548 (40/48) | 0.1423 (17/24) | 0.2696 (40/48) | 0.2303 (38/48) |
| 0 | 64 | 0.7446 (48/48) | 0.7903 (48/48) | 0.3608 (48/48) | 0.3565 (24/24) | 0.2507 (48/48) | 0.2906 (47/48) |
| 1 | 32 | 0.7081 (47/48) | 0.8225 (47/48) | 0.3802 (45/48) | 0.3087 (21/24) | 0.3306 (43/48) | 0.3041 (45/48) |
| 1 | 64 | 0.7383 (48/48) | 0.8524 (48/48) | 0.3626 (48/48) | 0.3243 (24/24) | 0.2609 (47/48) | 0.3435 (48/48) |
| 2 | 32 | 0.5953 (48/48) | 0.6507 (47/48) | 0.2183 (42/48) | 0.2 (20/24) | 0.2013 (40/48) | 0.1955 (41/48) |
| 2 | 64 | 0.7292 (47/48) | 0.8023 (47/48) | 0.3712 (46/48) | 0.3592 (23/24) | 0.2569 (44/48) | 0.3335 (46/48) |
| 3 | 32 | 0.7857 (47/48) | 0.8324 (48/48) | 0.448 (46/48) | 0.3782 (24/24) | 0.339 (45/48) | 0.33 (46/48) |
| 3 | 64 | 0.7584 (47/48) | 0.8512 (47/48) | 0.3152 (47/48) | 0.329 (24/24) | 0.2458 (46/48) | 0.2856 (46/48) |
| 4 | 32 | 0.7307 (48/48) | 0.7841 (48/48) | 0.3312 (44/48) | 0.3535 (23/24) | 0.3444 (43/48) | 0.3469 (45/48) |
| 4 | 64 | 0.7477 (48/48) | 0.808 (48/48) | 0.3489 (46/48) | 0.3499 (24/24) | 0.2205 (45/48) | 0.281 (46/48) |

Per family (pooled seeds, median NMSE, primary run): the trained compiler median is 0.70 / 522 (set2, n=32/64),
108 / 3362 (set3), 1803 / 1654 (weighted3), 0.24 / 0.70 (gated). In the primary run, 19-32 of 48 episodes per
(seed, n) have trained-compiler NMSE > 10; the exact (privileged) compiler is near 0 everywhere.

### Why the primary run failed
The digit donors are near-perfect classifiers, so their sigmoid outputs are saturated. On a 32/64 support the
response of a donor whose digit is rare or absent has a tiny spread (about 1e-5). Exp 09's `solve` standardizes
every feature by its support std (floored at 1e-12), and the LOO criterion on the support cannot see the problem.
On query images of that digit, the standardized feature becomes huge, and so does the error. This is a numerical
brittleness of the unchanged exp 09 compiler with saturated classifier donors, not poor donors. Synthetic exp 09
never hit it because its donors are smooth regressors with support spread similar to the query spread.

## Deviations
- **Post-hoc exploratory variant (not the gate result).** After seeing the primary failure, I ran one variant.
  The only change is that digit donors emit logits clipped to [-12, 12] instead of probabilities (`RESPONSE=logit`).
  Banks, splits, tasks, the compiler and pixel baselines are unchanged; the pixel baselines are reused from
  `results.csv`. It was chosen after seeing results. The +/-12 clip is arbitrary and was not tuned. Only this one
  variant was tried. Under it, all 60 gate medians are > 0 (summary_logit.json labels it "PASS" by the gate's
  arithmetic). Because it is post-hoc, it does **not** change the frozen verdict. It is a hypothesis for a fresh
  pre-registered run.
- The primary run's stdout was piped through `tail -20`, so only seed 4's progress line survives. All results are
  in the CSV/JSON files. The logit run's full log is in `run_logit.log`.
- `pixel_logistic` used `LogisticRegression(C=1.0)` as pre-registered. sklearn 1.10 warns that `C` is deprecated,
  but the behaviour is unchanged.

## Caveats
- One small dataset (8x8 digits), one donor architecture, one donor-bank recipe per seed. Digit classes are
  mutually exclusive, so set/weighted targets are linear in the one-hot donors. Only the `gated` family needs a real
  product interaction.
- Targets are in the compiler's grammar by construction, and `exact` shows the grammar is fully expressive. This
  measures donor transfer, not out-of-grammar generalization.
- Pixel baselines get the same 32/64 labels but no source data. Better tuned pixel models could narrow the gap.
- Donor diagnostics on the target pool are descriptive only and were not used for selection.

## Claim boundary
Pre-registered: the exp 09 compiler, used unchanged with probability-output classifier donors, does **not**
transfer to real digits. Its median paired delta is negative against random donors in 9/10 (seed, n) cells, against unrelated donors in 8/10, and against every pixel baseline in 10/10,
because of standardization blow-ups. Exploratory: with clipped-logit donor responses, the same compiler beat
random, unrelated and every pixel baseline in all 5 seeds and both support sizes. Median NMSE was 0.13-0.41 at
n=32 and 0.10-0.14 at n=64, against 0.36-0.40 for the best pixel baseline (RBF) at n=64. This is a post-hoc
result and needs a fresh frozen replication (new seeds, and ideally a second dataset) before it counts. Nothing
here bears on strict zero-target-information H1.
