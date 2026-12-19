# 53 · Sparse donor selection vs dense models on ALL donor outputs — frozen protocol

Frozen 18 Dec 2026 before any score was computed. Never edited after; deviations go in README.md.

**Question.** On the exp 47 setup, does the exp 09 `trained_compiler` (sparse donor/term selection by LOO) beat strong dense baselines fit on the same 32/64 support labels using ALL 12 trained-donor outputs (or hidden features)?

**Track.** Support-labelled composition. Not strict H1.

## Setup
- Banks b = 0..4: reuse `experiments/47_five_bank_replication/bank{b}/bank.pt` (no retraining), loaded with exp 09 `compiler.load_banks`; trained arm only.
- In-grammar targets: exp 47 `run.episodes(b, mean, std)` unchanged (pair 24, triple 24, link 16 episodes per bank). Main families = pair + triple (48 per bank).
- Support = first n of the 64 support points, n in {32, 64}; query = the 1,024 query points. Metric NMSE = mean sq err / var(y_query).
- trained_compiler: exp 09 `solve(z_support, y, candidates(12))` + `predict`, unchanged.

## Dense baselines (all fit on the same support, all 12 trained donor outputs z)
- `ridge_lin`: ridge on standardised z (12 feats), unpenalised intercept, lambda chosen by exact LOO over logspace(-6, 4, 41) x n.
- `ridge_poly2`: same, on z + squares + all pairwise products (90 feats).
- `lasso_poly2`: sklearn LassoCV on standardised poly2 features, 5-fold CV (shuffled, fixed seed), 60 alphas, max_iter 20000.
- `enet_poly2`: sklearn ElasticNetCV, l1_ratio in {0.1, 0.5, 0.9}, otherwise as lasso.
- `ridge_hidden`: ridge (dual/kernel form, exact LOO lambda over the same grid) on the concatenated standardised last-hidden-layer activations of all 12 donors (12 x 224 = 2688 feats).
- Descriptive only (not gated): `ridge_poly3` (z, squares, all distinct pair and triple products: 310 feats, same LOO ridge).

## Out-of-grammar targets (descriptive only)
Per bank, 5 families x 8 donor groups x 2 draws = 80 episodes, built on the exact standardised relevant truths z (as exp 47 does), same support/query input scheme with fresh seeds, plus a random scalar offset in [-0.35, 0.35]:
- `sin_sum`: sin(w . a), a = 2 donors, |w_i| in [0.8, 1.5] random sign.
- `ratio`: a1 / (1 + a2^2).
- `max3`: max(a1, a2, a3).
- `compose`: g(w . a) for 2 donors, g a fresh random 1-32-1 tanh MLP (weights N(0,1), output rescaled to unit std on a reference grid).
- `unrelated`: a fresh `truths(x, new_seed)` column (a new random function not in the bank).

## Gate (primary, pre-registered)
For each bank b, n in {32, 64} and each of the 5 gated dense baselines, compute the median over the 48 main (pair+triple) episodes of the paired NMSE difference (baseline - trained_compiler). PASS iff every one of the 5 x 2 x 5 = 50 medians is > 0. Any non-positive median = FAIL (reported as such).

## Descriptive
Banks-won counts (out of 5) per baseline x n for main, link, and each off-grammar family; per-bank median NMSE per method/family. No pooled episode p-values.

## Sanity check
trained_compiler NMSE on bank 0 must match exp 47 bank0/results.csv (same episodes) to within 1e-6 median; otherwise report as a deviation.

**Claim boundary.** Synthetic 8-D regression banks only; says nothing about real models, zero-shot synthesis, or other architectures.
