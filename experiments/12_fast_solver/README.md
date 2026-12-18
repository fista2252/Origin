# ORIGIN — batched algebraic solver pilot

15 December 2026. Follow-up to the independent-population solver. This is a candidate for review, not an integrated V1 test.

## Mechanism

Conditional on a projection t, the nonlinear head is linear in its coefficients. Solve regularized least squares in batches over 35 projection scales and shifts. Screen groups, retain the best candidate per head, and optionally refine it with at most 18 nonlinear function evaluations. The original support-only CV and switching thresholds are retained. Vectorized screening implements the same ridge/LOO score.

## Evidence

48 fresh composition tasks with disjoint donor groups, 32 and 64 nested labels, 1,024 query inputs, three reused independently trained donor populations. Six methods on 96 clean cases and two on 48 noisy-support cases: 672 measurements. No new donor training.

| Method | Median NMSE | Passes (<0.05) | Median head-fit ms |
|---|---:|---:|---:|
| Old adaptive | 0.017161 | 94/96 | 337.88 |
| Grid + refinement | 0.017264 | 94/96 | 66.64 |
| Grid only | 0.024647 | 86/96 | 44.47 |
| Polynomial | 0.041338 | 54/96 | 14.10 |
| Refined random | 0.925961 | 0/96 | 76.32 |
| Refined unrelated | 0.928466 | 0/96 | 77.81 |

All locally frozen primary criteria met by refined method. Ratio of median times 5.07x; median paired speed ratio 4.24x. Identical pass/fail cases to old adaptive. Largest family/budget median increase 0.000668 (asymmetric at 32 labels); all others <=0.000003. Trained refined beats each control in 96/96 paired cases. Grid-only misses accuracy gate. Two asymmetric failures remain.

At 64 labels with 5% Gaussian label noise: old NMSE 0.016670, 47/48 passes, 318.35 ms; refined 0.017853, 46/48 passes, 69.51 ms. No robustness advantage established. Three predetermined saturation exports reloaded in fresh process (max differences <8.36e-7); each has 26,883 donor parameters plus fitted buffers. Four focused unit tests passed locally. Full repository suite was not run.

## Reproduce

From this directory, install requirements, run `python -m unittest test_fast -v`. Run `python prepare.py` to regenerate trusted local donor caches; the original exact caches and binary exports are in the separate downloadable research bundle, not this branch. Only load trusted local caches (weights_only=False). The benchmark writes 112 measurements per chunk. Run `python benchmark.py 31003 0 8` and `python benchmark.py 31003 8 16`, then repeat for 32003 and 33003. All six result CSV files are included (line endings normalized for Git). Use `python replay.py` with the exported models and probes from the bundle. Training may vary across environments.

The original dispatcher is benchmark_frozen.py, matching the original benchmark.py hash in FREEZE.sha256. After a timeout, execution was split by bank/index range and output filename only; see DISPATCH.sha256 for the executed dispatcher. No solver or scoring changes. The first incomplete run was discarded. The freeze is local, not a public preregistration. 

## Review decision

Keep as a candidate, not a merge recommendation without review. Speed is head fitting only, not end-to-end construction/inference or amortized lifecycle. Timings depend on CPU scheduling. Same three source banks and synthetic domain; neither independent new source populations nor genuine domain breadth. No matched conventional target MLP or full lifecycle result. No novel universal solver claim. Next test larger independent banks and matched-quality lifecycle cost, then distinct task families. Main and V1 readiness remain unchanged.
