# SFS-013 — Disjoint source/target primitive families

**Completed exploratory CPU test: 16 paired seeds, executed concurrently in an 8-worker pool.**

## Question and protocol
Source functions are generated from sinusoidal/hinge/tanh/cosine atoms; targets use independent sigmoid/Gaussian/absolute-value/square-wave atoms. This removes the shared latent atom bank.

All methods use the same 32 target support observations. Compare source-derived rank-6 PCA, a 10-curve random basis, degree-12 polynomial ridge and RBF kernel ridge. Score is normalized MSE on a 401-point grid; lower is better.

## Result
Median PCA NMSE 0.30648; polynomial 0.15367; RBF 0.13554; random basis 1.24631.

Per-seed results are in `results.csv`.

## Interpretation
PCA is much worse than RBF and polynomial. It transfers somewhat better than random features but does not generalise the learned basis to an independent function family.

## Limits
Synthetic one-dimensional tasks only; fixed hyperparameters; 16 seeds are exploratory. This does not discover primitives from scratch or construct neural-network weights. It tests the narrower question of when a source-derived basis transfers.
