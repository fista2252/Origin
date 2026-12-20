# SFS-008 — Noisy nonlinear transfer

**Execution status: COMPLETED — exploratory synthetic CPU test.** Eight independently seeded trials, executed in an 8-worker thread pool as part of a 64-trial batch.

## Question
Does a PCA basis learned only from source-function observations represent a held-out target built using the **tanh mixture (0.02 noise)** operator, with only 16 target support observations?

## Protocol
- Eight seeds; each seed generates eight latent one-dimensional functions from a mixed library (sinusoidal, hinge, tanh and cosine functions).
- 32 source functions are generated as random linear mixtures of the latent functions. PCA sees only these source curves, not the target's full curve.
- Target uses a separately drawn combination of three latent functions and the operator above.
- Compare: rank-6 PCA basis, 10 random basis curves, degree-12 polynomial ridge, and RBF kernel ridge. All target methods receive the same support observations.
- Score: normalized MSE on a 401-point evaluation grid. Lower is better.

## Results
Median PCA NMSE: **0.13906**. PCA beat 8/8 vs random, 7/8 vs polynomial and RBF.

Per-seed raw results are in `results.csv` (columns: PCA, random basis, polynomial ridge, RBF kernel ridge).

## Interpretation
PCA performs well in this noisy tanh-mixture condition, beating each baseline in most paired seeds. This remains family-conditioned: source and target share the same latent atom library.

## Critical limitations
This is **not blind primitive discovery**: the target and source are generated from the same latent function family by construction. PCA is a standard dimensionality-reduction method, not a new atom-discovery algorithm. The polynomial and RBF settings are fixed rather than validation-tuned. Eight seeds are exploratory, not confirmatory. No neural-network architecture or weight tensor is generated.

## Next discriminator
Use disjoint source and target primitive families, include a query-budget-matched random-source control, tune conventional baselines on validation-only data, and test whether a discovered representation can construct a small neural network on a held-out task.
