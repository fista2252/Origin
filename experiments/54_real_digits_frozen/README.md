# Exp 54: exp 49 rerun with the clipped-logit donor response frozen in advance

## Question
Exp 49's pre-registered (probability) gate FAILED. A post-hoc variant, where digit donors emit logits clipped to
[-12, 12], won all 60 contrasts. Does that variant replicate when it is pre-registered and run on fresh seeds? And does
the sparse 1-3 donor compiler beat **dense** ridge over all donor outputs? The exp 49 verifier and
`docs/SWARM_CRITIQUE_2026-12-18.md` both said this baseline was missing. The design and gate are in `PROTOCOL.md`,
which was written and timestamped before any score existed.

## What ran
- `python run.py` writes `results.csv` (4,560 rows), `donor_diagnostics.json` and `run.log`. `python analyze.py`
  writes `summary.json` and `analyze.log`. `table.md` is generated from `summary.json`.
- `run.py` is exp 49's `run.py` with these changes only: `RESPONSE = "logit"` is fixed, so there is no probability run;
  seeds are 10-14 (exp 49 used 0-4); threads are set to 2; and there are two new baselines. `donor_ridge` is
  `RidgeCV(alphas=logspace(-3,3,13))` with efficient LOO/GCV, fit on all 12 trained-bank donor responses (raw clipped
  logits plus 2 scalars). `pixel_donor_ridge` is the same RidgeCV on [64 pixels, 12 donor responses]. The exp 09
  `compiler` and `benchmark.kernel_fit` are imported unchanged. `analyze.py` is exp 49's with the 2 new baselines added
  to the gate list and a per-family dense contrast.
- Versions: Python 3.13.15, torch 2.14.1+cu126 (CPU, 2 threads), numpy 2.5.5, scikit-learn 1.10.0, scipy 1.18.1.
  Wall time was about 18 min on a shared PC. Seeds 12 and 13 were slow during bank fitting (about 230 s each), which
  was probably contention from a sibling job.
- 5 seeds x 4 families x 12 tasks x 2 support sizes = 480 episodes per method. The seed is the unit.

Donor quality on the TARGET pool: the trained digit donors have median AUC 0.996-0.998 and the trained scalar donors
have NMSE 0.0003-0.0005. The random and unrelated banks are at chance (AUC 0.39-0.58, scalar NMSE 0.98-4.7).

## Result: pre-registered gate = **PARTIAL** (66/80 medians > 0)

- **Exp 49's logit result replicates on fresh seeds.** All 60 of exp 49's contrasts are > 0 in every seed and both n:
  random and unrelated banks, pixel ridge, logistic, RBF and support MLP. The trained compiler's median NMSE is
  0.147-0.218 at n=32 and 0.095-0.159 at n=64. Pixel RBF, the best donor-free baseline, gets 0.49-0.58 and 0.35-0.40.
- **The compiler does not beat dense donor ridge.** It has 14 of 20 dense-baseline medians <= 0. Seeds 10, 12, 13 and
  14 lose on at least one; seed 11 wins narrowly. Per-seed medians are small, -0.022 to +0.005, and the compiler wins
  only 15-27 of 48 episodes. Median NMSE is about equal: compiler 0.095-0.218, donor_ridge 0.103-0.180, pixel_donor_ridge
  0.105-0.196.
- **Per family (secondary, not gated)** shows where each method wins:
  - `set2`: a tie (9/20 dense medians <= 0, all |delta| < 0.013).
  - `set3` and `weighted3`: dense ridge wins in almost every case (18/20 and 20/20 medians <= 0; seed 11 at n=32 on set3 is the exception). For example, set3 at n=32 has median
    NMSE 0.42 for the compiler vs 0.15 for donor_ridge. These are linear functions of the one-hot donors, and dense ridge
    spreads weight more stably than an exact 3-donor multilinear fit chosen by LOO.
  - `gated` (the only family with a real product term): the compiler wins in every seed and n vs both dense baselines
    (20/20 medians > 0, 7-12 of 12 wins). Median NMSE is 0.168 vs 0.320 at n=32 and 0.086 vs 0.204 at n=64.

See `table.md` for the per-seed and per-family tables.

## Interpretation (claim boundary)
Clipped-logit donor outputs are a real fix, now confirmed on fresh pre-registered seeds. Reading out frozen
source-trained donors beats every donor-free pixel learner by a wide margin. That gain comes from the **donors**, not
from sparse selection: a plain LOO ridge over the same 12 donor outputs is as good or better on the linear families.
The compiler adds value only where the target needs a multiplicative interaction, which is inside its multilinear
grammar and outside a linear probe's. This applies to one small dataset (8x8 digits), one donor architecture, and
in-grammar targets with 32/64 labels. It is not strict H1, and it says nothing about scale, out-of-grammar targets
or other data.

## Deviations
- None from `PROTOCOL.md`. The per-family dense contrast is the secondary analysis that the protocol pre-declared. The
  sklearn `LogisticRegression(C=...)` FutureWarning (deprecated `C`) floods `run.log`, but behaviour is unchanged, as in
  exp 49.

## Caveats
- Dense ridge got no product features. A ridge over donor outputs plus pairwise donor products would probably close the
  `gated` gap, and that has not been tested.
- The donors were trained on about 900 labelled source images in the same label space, so all donor methods have a
  large information advantage over the pixel baselines (the same asymmetry as exp 49).
- `pixel_logistic` (C=1) and `support_mlp` are untuned, as in exp 49.
- The exact compiler is privileged and reaches near 0. It is a grammar-expressivity check, not a baseline.
