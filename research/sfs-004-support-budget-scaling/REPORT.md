# SFS-004 — Target-support budget scaling

**Status: PART (single-seed diagnostic; not confirmatory).**

## Question
How does the source-discovered basis behave as target support observations increase?

## Run
Eight concurrent CPU trials on a mixed latent source family, using support budgets 4, 8, 12, 16, 24, 32, 48, and 64. Each used 16 source functions, 128 probes, noise 0.02, and a held-out product target. Compared PCA-discovered components plus pairwise products, equal-size random features, degree-9 polynomial regression, and fixed-bandwidth RBF kernel ridge. One deterministic seed was used per budget.

## Results
Median normalized MSE across the eight budget points (not a statistical median over independent seeds):

| Method | Median NMSE |
|---|---:|
| Discovered basis + products | 0.00207 |
| Random features | 2.22834 |
| Polynomial degree-9 | 0.00167 |
| RBF kernel | 0.00254 |

The individual discovered-basis NMSE values varied substantially at low support (0.828 at 4 points; 0.030 at 8; 0.0033 at 12) and were small at larger support. Polynomial regression was slightly better by the across-budget median.

## Interpretation
More support generally makes the product task easier, but this run does not establish an atom advantage: the polynomial baseline matched or beat the discovered representation, and each budget used only one seed. This is a diagnostic, not evidence for scaling.

## Next test
Repeat with at least 10 paired seeds per support budget, tune all baselines using validation-only data, include unseen operators and independent source/target families, and report paired effect sizes and uncertainty intervals.
