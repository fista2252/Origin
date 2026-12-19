# SFS-014 — Source relevance control

**Completed exploratory CPU test: 16 paired seeds, executed concurrently in an 8-worker pool.**

## Question and protocol
Target functions are generated from the source-family atom bank. Compare PCA learned from the relevant source library against PCA learned from an independent, unrelated target-family source library. Same target support indices and methods.

All methods use the same 32 target support observations. Compare source-derived rank-6 PCA, a 10-curve random basis, degree-12 polynomial ridge and RBF kernel ridge. Score is normalized MSE on a 401-point grid; lower is better.

## Result
Median relevant-source PCA NMSE 0.00103 vs unrelated-source PCA 0.36035. Random 1.23024; polynomial 0.54863; RBF 0.31862.

Per-seed results are in `results.csv`.

## Interpretation
The source library's relevance matters: a basis learned from related source functions is dramatically better than a basis learned from an unrelated library. This is a useful control, but it only shows transfer within the shared source family.

## Limits
Synthetic one-dimensional tasks only; fixed hyperparameters; 16 seeds are exploratory. This does not discover primitives from scratch or construct neural-network weights. It tests the narrower question of when a source-derived basis transfers.
