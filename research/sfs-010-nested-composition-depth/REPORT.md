# SFS-010 — Nested composition depth

**Completed exploratory synthetic CPU test: 8 seeds.**

## Question
Can a source-only rank-6 PCA basis represent a held-out target using three nested tanh compositions?

## Protocol
Eight latent functions per seed (sinusoidal, hinge, tanh and cosine); 32 source curves are random mixtures. PCA sees only source curves. Target receives 24 support observations. Baselines receive the same support: 10 random basis curves, degree-12 polynomial ridge and RBF kernel ridge. Score is normalized MSE on a 401-point grid; lower is better.

## Result
Median PCA NMSE: **0.34512**. PCA beat random and polynomial in 8/8 seeds and RBF in 5/8.

Raw per-seed scores are in `results.csv`.

## Interpretation
PCA has a consistent edge over random and polynomial features, but RBF remains better in 3/8 seeds. This is a partial signal for nested smooth functions, not general compositionality.

## Limits
Source and target share the same latent function library by construction. This is not blind primitive discovery or cross-family transfer. PCA is a standard method; baseline settings are fixed, not validation-tuned. No neural-network architecture or weights were generated. Treat as exploratory only.

## Next discriminator
Use disjoint source/target primitive families, a query-budget-matched random-source control, tuned baselines and a held-out neural-network construction task.
