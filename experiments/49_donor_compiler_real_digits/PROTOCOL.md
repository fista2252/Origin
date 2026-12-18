# Exp 49 protocol: exp 09 donor compiler on real data (sklearn digits)

Frozen before any score was generated (18 Dec 2026).

## Question
Does the exp 09 support-labelled donor compiler (`compiler.candidates` + `compiler.solve`: exhaustive 1-3 donor
multilinear head, standardized ridge, analytic LOO with complexity multiplier) still beat matched donor controls and
pixel-space baselines when the donors are small frozen networks trained on **real** data (sklearn `load_digits`) and
the targets are new composite tasks built from source labels?

## Overlap with the registry
Exp 13/14/23/24 use digits but test checkpoint transport / representation transfer, not the exp 09 compiler.
Exp 33 tested composition of shallow-MLP features on visual attributes and failed (zero-shot 50%), but used a learned
ridge readout, not the exp 09 1-3 donor multilinear selector with frozen scalar donors. No registry row runs the exp 09
compiler on real data, so this experiment is new as specified. It is NOT strict H1 (targets use 32/64 labels).

## Data and splits (per seed)
- `load_digits` (1797 x 64, pixels / 16). Stratified 50/50 split into a SOURCE pool and a TARGET pool
  (`train_test_split(..., stratify=label, random_state=seed)`). Donors only ever see SOURCE images.
- Target support (32 or 64) and query sets are drawn only from the TARGET pool: support = random draw of 64 target
  indices per task (32-label condition = first 32), query = all remaining target-pool images (~834).
  If the support y (for the given n) has zero variance, redraw the support (recorded).

## Donor banks (12 scalar donors each, MLP 64->128->128->1 GELU, full-batch AdamW lr 1e-3, wd 1e-4, 600 steps)
- Donors 0-9: one-vs-rest digit d (BCE with logits); donor response = sigmoid probability.
- Donor 10: `top` = ink fraction in the top 4 rows; donor 11: `asym` = (left-half ink - right-half ink)/total ink.
  Both standardized on the SOURCE pool, trained with MSE; response = network output.
- **trained**: the above. **random**: the same networks at their unchanged initialization (same seed).
- **unrelated**: same architecture and same source labels, trained on SOURCE images under a fixed random pixel
  permutation (per seed), then applied to unpermuted images (a trained bank computing an unrelated function of pixels).
- **exact** (privileged upper reference, not gated): true one-hot labels and true `top`/`asym` values.

## Target families (12 tasks per family per seed; coefficients fresh per task)
Let I_S = 1[label in S]; s_k the standardized true pixel scalar k in {top, asym}; signed(lo,hi) = U(lo,hi) * random sign.
1. `set2`: y = I_S, |S| = 2 (OR of two digit memberships).
2. `set3`: y = I_S, |S| = 3.
3. `weighted3`: y = sum_{d in S} w_d 1[label = d], |S| = 3, w_d = signed(0.5, 1.5).
4. `gated`: y = a I_S + b s_k + c I_S s_k, |S| = 2, a,b = signed(0.3, 0.8), c = signed(0.7, 1.35).
Digit sets and k drawn with `np.random.default_rng([seed, family_index, task_index])`.

## Methods
- `trained_compiler` (primary), `random_compiler`, `unrelated_compiler`, `exact_compiler`: exp 09
  `solve(z_support, y, candidates(12))` imported unchanged, `predict` on query responses.
- `pixel_ridge`: RidgeCV on pixels, alphas logspace(-3, 3, 13), efficient LOO.
- `pixel_logistic` (binary families set2/set3 only): LogisticRegressionCV-free: LogisticRegression(C=1.0), predicted
  probability used as the prediction. If the support has <2 examples of a class, it predicts the support mean.
- `pixel_rbf`: exp 09 `benchmark.kernel_fit(x, y, "rbf")` (LOO over 4 bandwidths x 5 ridges) on pixels.
- `support_mlp`: 64->64->64->1 GELU on pixels, standardized y, full-batch AdamW lr 2e-3, wd 0.01, 300 steps,
  torch seed derived from (seed, family, task, n).

## Score
Query NMSE = mean((y - yhat)^2) / var(y) on the query set. Paired delta for baseline B on an episode = NMSE_B - NMSE_trained_compiler (positive = compiler better).

## Seeds
Five independent seeds: 0, 1, 2, 3, 4 (each defines split, donor initialization, permutation, and task draws).
Seed is the unit of analysis.

## Gate (pre-registered)
For each seed (5) and support size n in {32, 64}, compute the median paired delta over that seed's 48 episodes
(all four families pooled; logistic: over the 24 binary-family episodes) for each of:
random_compiler, unrelated_compiler, pixel_ridge, pixel_logistic, pixel_rbf, support_mlp.
- **PASS**: every one of the 5 x 2 x 6 = 60 medians is > 0.
- **PARTIAL**: all medians vs random_compiler and unrelated_compiler are > 0 (donor-control contrasts pass), but at least one pixel-baseline median is <= 0.
- **FAIL**: otherwise.
Secondary (not gated): per-family medians, compiler exact-group match rate, fraction of episodes with NMSE < 0.05,
donor quality on the TARGET pool (AUC / NMSE).

## Claim boundary
A PASS shows the exp 09 compiler transfers to one small real image dataset with donors trained on disjoint images of
the same label space, for target tasks inside the compiler's grammar (functions of 1-3 donor outputs). It says nothing
about strict zero-target-information H1, out-of-grammar tasks, other datasets, or scale.
