# SFS-011 — Threshold-operator OOD

**Completed exploratory synthetic CPU test: 8 seeds.**

## Question
Can a source-only rank-6 PCA basis represent a held-out target using thresholded linear mixture?

## Protocol
Eight latent functions per seed (sinusoidal, hinge, tanh and cosine); 32 source curves are random mixtures. PCA sees only source curves. Target receives 24 support observations. Baselines receive the same support: 10 random basis curves, degree-12 polynomial ridge and RBF kernel ridge. Score is normalized MSE on a 401-point grid; lower is better.

## Result
Median PCA NMSE: **1.51231**. PCA beat random in 7/8 but polynomial and RBF in only 1/8 each.

Raw per-seed scores are in `results.csv`.

## Interpretation
The source-derived basis fails to capture threshold semantics. It beats random features but loses badly to conventional regression in nearly every seed.

## Limits
Source and target share the same latent function library by construction. This is not blind primitive discovery or cross-family transfer. PCA is a standard method; baseline settings are fixed, not validation-tuned. No neural-network architecture or weights were generated. Treat as exploratory only.

## Next discriminator
Use disjoint source/target primitive families, a query-budget-matched random-source control, tuned baselines and a held-out neural-network construction task.
