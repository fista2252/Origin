# Exp 54 protocol: exp 49 rerun with the clipped-logit donor response frozen in advance

Frozen before any score was generated (18 Dec 2026). Not to be edited after the run; deviations go in README.md.

## Question
Exp 49's primary (probability-response) gate FAILED; a post-hoc variant with digit donors emitting logits clipped to
[-12, 12] passed all 60 contrasts. Does that variant pass again when it is the pre-registered method, on seeds never
used in exp 49, and does the 1-3 donor compiler beat *dense* linear probes over all donor outputs (the baseline the
exp 49 verifier and `docs/SWARM_CRITIQUE_2026-12-18.md` said was missing)?

## Design (identical to exp 49 `PROTOCOL.md` unless stated)
- Data, SOURCE/TARGET 50/50 stratified split, donor banks (trained / random-init / unrelated pixel-permuted / exact
  privileged), MLP 64->128->128->1 x12, training recipe, target families (set2, set3, weighted3, gated; 12 tasks each),
  support sizes 32/64 (32 = first 32 of the 64 draw), query = rest of TARGET pool, NMSE score: all unchanged.
  Code: exp 49 `run.py` copied, with the changes below. exp 09 `compiler.candidates/solve/predict` and
  `benchmark.kernel_fit` imported unchanged.
- **Donor response (frozen method):** digit donors 0-9 emit raw logits clipped to [-12, 12]; scalar donors 10-11
  emit raw network output. This applies to trained, random and unrelated banks (as in exp 49's logit variant).
  No probability run.
- **Seeds:** 10, 11, 12, 13, 14 (exp 49 used 0-4). Seed defines split, bank init (torch seed 1000+seed, unrelated
  2000+seed), permutation (7000+seed) and task draws (`default_rng([seed, family, task])`). Seed is the unit.
- Threads: torch / BLAS 2 threads, CPU.

## Methods
Kept from exp 49: `trained_compiler` (primary), `random_compiler`, `unrelated_compiler`, `exact_compiler`
(privileged, not gated), `pixel_ridge`, `pixel_logistic` (set2/set3 only), `pixel_rbf`, `support_mlp`.

New dense donor baselines (fit on the support labels only):
- `donor_ridge`: sklearn `RidgeCV(alphas=logspace(-3, 3, 13))` (efficient LOO / GCV lambda selection, intercept fit)
  on all 12 trained-bank donor responses (clipped logits + 2 scalars), raw (no extra standardization).
- `pixel_donor_ridge`: same `RidgeCV` on the concatenation [64 pixels, 12 trained-bank donor responses].

## Gate (pre-registered)
For each seed (5) and n in {32, 64}, compute the median paired delta (NMSE_baseline - NMSE_trained_compiler; >0 =
compiler better) over that seed's 48 episodes (pixel_logistic: the 24 binary-family episodes) for each of the 8
baselines: random_compiler, unrelated_compiler, pixel_ridge, pixel_logistic, pixel_rbf, support_mlp, donor_ridge,
pixel_donor_ridge.
- **PASS**: all 5 x 2 x 8 = 80 medians > 0.
- **PARTIAL**: all medians vs random_compiler and unrelated_compiler > 0, but at least one other median <= 0.
- **FAIL**: otherwise.
Secondary (not gated): the same contrast restricted to donor_ridge / pixel_donor_ridge per family (the gated family
is the only one needing a product; the linear dense probe cannot express it), exact-group rate, frac NMSE < 0.05,
donor quality on TARGET pool.

## Claim boundary
PASS = exp 49's logit result replicates on fresh seeds with a frozen method, and sparse 1-3 donor selection beats
dense LOO ridge over the same donors on these in-grammar targets. It says nothing about strict H1, out-of-grammar
targets, other datasets or scale. If dense ridge wins on the linear families but loses on `gated`, the compiler's
value is the multilinear grammar, not selection per se.
