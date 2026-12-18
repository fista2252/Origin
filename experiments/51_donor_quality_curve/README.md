# 51 - Donor quality curve for the exp 09 donor compiler

**Status: PASS (all pre-registered gates G1, G1b, G2, G3 pass in 3/3 seeds).** Track: support-labelled composition, not strict H1.

## Question

Exp 09 used near-perfect donors (probe NMSE ~0.003). Does the compiler's advantage survive donors that are 10-100x worse
(under-trained) or trained on noisy labels? Or does it need near-perfect source models, which real zoos will not have?
No registry entry varies donor quality (exp 09/11/12/47 all use 640 clean steps). See `PROTOCOL.md` (frozen before any run).

## What ran

- `run.py SEED` for SEED = 0, 1, 2 (sequential, CPU, 1 thread, CUDA hidden); then `analyze.py`.
  Wall time 714 s, 634 s, 590 s per seed. torch 2.14.1+cu126 (CPU use only), numpy 2.5.5.
- Exp 09's `source.py` (truths, ParallelMLP 8-224-224-224-1), `compiler.py` (solve/candidates/predict) and `benchmark.py`
  (kernel_fit, ordinary_models = support-only MLP) imported unchanged (no bytecode written to exp 09's folder).
- Per seed: new independent truths, source inputs, init, minibatch order, noise draw, group split and task draws.
  One 12-donor relevant bank trained from the same init at T in {0,10,20,40,80,160,320,640} AdamW steps (exp 09 schedule
  scaled to T), plus T=640 on labels with Gaussian noise sd 0.3 / 1.0 / 3.0 (labels have unit variance).
- 48 main episodes per seed (12 pair + 12 triple groups x 2 task draws), n = 32 and 64 support labels, 1,024 queries.
- Files: `results_seed{0,1,2}.csv` (2,400 rows each, raw per-episode NMSE, selected donors, exact-group flag),
  `probe_seed{0,1,2}.json` (per-donor probe NMSE per condition, timings), `summary.csv` (per seed x condition x n),
  `summary.json` (gate evaluation), `analysis_stdout.txt`, `run_seed*.log`.

## Results (n = 64, median over 48 episodes per seed; seeds 0 / 1 / 2)

| Donor condition | Donor probe NMSE | Compiler NMSE | Episodes < 0.05 | Exact group /48 | donor_rbf | 
|---|---|---|---|---|---|
| T0 (untrained) | 1.00 / 1.00 / 1.00 | 0.927 / 0.930 / 0.901 | 0 / 0 / 0 | 0 / 1 / 0 | 0.64 / 0.73 / 0.78 |
| T10 | 0.32 / 0.30 / 0.31 | 0.509 / 0.657 / 0.644 | 0 / 0 / 0 | 29 / 18 / 21 | 0.53 / 0.53 / 0.57 |
| T20 | 0.24 / 0.23 / 0.26 | 0.489 / 0.564 / 0.574 | 0 / 0 / 0 | 29 / 23 / 22 | 0.50 / 0.52 / 0.57 |
| T40 | 0.18 / 0.17 / 0.19 | 0.366 / 0.405 / 0.431 | 0 / 0 / 0 | 35 / 31 / 27 | 0.50 / 0.49 / 0.56 |
| **T80 (= c\*, the ~0.05 condition)** | **0.069 / 0.044 / 0.062** | **0.134 / 0.109 / 0.156** | 0 / 0 / 0 | **48 / 47 / 43** | 0.40 / 0.34 / 0.39 |
| T160 | 0.019 / 0.015 / 0.016 | 0.037 / 0.032 / 0.032 | 38 / 44 / 43 | 48 / 48 / 47 | 0.29 / 0.28 / 0.25 |
| T320 | 0.0087 / 0.0077 / 0.0080 | 0.017 / 0.016 / 0.016 | 47 / 47 / 48 | 48 / 48 / 48 | 0.24 / 0.21 / 0.20 |
| T640 (exp 09 budget) | 0.0025 / 0.0030 / 0.0030 | 0.0051 / 0.0072 / 0.0060 | 48 / 48 / 48 | 48 / 48 / 48 | 0.23 / 0.20 / 0.18 |
| T640, noise sd 0.3 | 0.0068 / 0.0064 / 0.0067 | 0.013 / 0.014 / 0.012 | 48 / 48 / 48 | 45 / 48 / 48 | 0.24 / 0.23 / 0.19 |
| T640, noise sd 1.0 | 0.018 / 0.017 / 0.015 | 0.036 / 0.034 / 0.032 | 44 / 45 / 43 | 46 / 47 / 47 | 0.27 / 0.27 / 0.24 |
| T640, noise sd 3.0 | 0.063 / 0.058 / 0.049 | 0.100 / 0.101 / 0.095 | 0 / 0 / 0 | 47 / 48 / 47 | 0.36 / 0.33 / 0.34 |

Donor-free baselines (n = 64, independent of condition): support_mlp median 0.760 / 0.791 / 0.713; raw_rbf 0.559 / 0.611 / 0.593.
Privileged exact-source compiler: see `summary.csv` (`exact_compiler_median`).

Median paired difference at c\* = T80, n = 64 (baseline minus compiler; positive = compiler better):
vs support_mlp +0.641 / +0.695 / +0.548; vs raw_rbf +0.421 / +0.519 / +0.415.

At n = 32 the same shape holds (c\*: compiler 0.151 / 0.128 / 0.205, exact group 43 / 39 / 33), see `analysis_stdout.txt`.

## Gates (pre-registered; evaluated by `analyze.py`)

| Gate | Result |
|---|---|
| G1: c\* compiler beats support_mlp at n=64 (median paired diff > 0 and lower median), all seeds | **PASS** 3/3 |
| G1b: c\* compiler beats raw_rbf at n=64, all seeds | **PASS** 3/3 |
| G2: every clean condition with probe NMSE <= 0.2 (T40..T640) beats support_mlp at n=64, all seeds | **PASS** 15/15 |
| G3: noise sd 1.0 donors beat support_mlp and raw_rbf at n=64, all seeds | **PASS** 3/3 |
| c\* probe NMSE within [0.02, 0.125] | yes (0.069 / 0.044 / 0.062) |

Overall: **PASS**.

## What this shows

1. **Graceful, roughly linear degradation.** Across 3 seeds and 10 trained conditions, the compiler's target NMSE is about
   1.6-2.5x the donor probe NMSE (n = 64). No cliff: quality degrades smoothly with donor error. Composition does not
   require near-perfect donors to beat support-only baselines; it requires them only to reach exp 09's absolute accuracy.
2. **Structure recovery is more robust than accuracy.** With donors at probe NMSE ~0.05-0.07 the compiler still picks the exact
   donor group in 43-48 of 48 episodes (n = 64), although none of the episodes reaches NMSE < 0.05.
3. **The absolute threshold matters.** Exp 09's "< 0.05 NMSE" success criterion needs donor probe NMSE of roughly 0.02 or better;
   at probe ~0.05 the compiler gets ~0.11-0.16 target NMSE. So "beats baselines" is robust; "near-exact synthesis" is not.
4. **Label-noise donors behave like donors of the same probe NMSE.** Noise sd 1.0 (signal-to-noise 1:1 on source labels) still gives
   probe ~0.017 and compiler ~0.033, because 24,576 source samples average the noise out. Probe NMSE, not the corruption type,
   predicts compiler quality in this grammar.
5. **Crossover with donor-free baselines.** Untrained donors (T0) lose to both donor-free baselines in all seeds; at T10
   (probe ~0.3) the compiler is roughly tied with raw_rbf (paired median +0.006 / -0.056 / -0.035). The advantage over raw_rbf
   appears once donor probe NMSE is below about 0.25.

## Caveats

- Support_mlp is a weak baseline here (median NMSE 0.71-0.79, not far from predicting the mean); passing G1 is a low bar.
  G1b against raw_rbf is the more informative gate and also passes.
- Donor error here is pure approximation error to the *correct* mechanism. Targets are composed from exactly the source functions
  the donors approximate. Real zoos will add mechanism mismatch (donors of related but different functions), which this does not test.
- Label noise is iid Gaussian with a large source sample; structured or systematic label corruption was not tested.
- One synthetic grammar (exp 09's), one architecture, one donor count (12), main families only (link family not scored).
- 3 seeds; the claim is per-seed unanimous, not a population estimate. Exp 09's common-mode target offset (registry A14) is kept as is.
- `ordinary_models` reseeds torch with exp 09's fixed seed 8803 in every seed; support_mlp initialisations are therefore
  the same across seeds (data differ).

## Deviations

None. The first background command returned exit code 1 only because of a trailing `tail -3` with an invalid option in Git Bash;
all three seed runs completed (logs show `2400 rows`) before that.

## Claim boundary

Within exp 09's synthetic 8-D composition grammar with support labels (32/64), the donor compiler's advantage over
support-only baselines (MLP and RBF on raw inputs) holds for donors with probe NMSE up to ~0.2 and for donors trained with
1:1 label noise, and its target error scales at about 2x donor probe NMSE. This is not evidence for strict zero-label H1,
for real checkpoints, or for donors whose underlying mechanism differs from the composed one.
