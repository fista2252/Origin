# SFS-002 — Data-driven function-subspace discovery

**Status: PART (exploratory synthetic evidence; not blind primitive discovery).**

## Question
Can a representation inferred from a library of source functions recover a reusable low-dimensional computational basis, then express held-out functions more accurately than an equal-rank random basis?

## Run
24 CPU trials, executed concurrently (12 workers), across four source families: smooth, piecewise-linear, mixed, and oscillatory. Each trial used 8–32 source functions, 64–96 fixed input probes, and noise levels 0–0.1. A rank-4 basis was inferred by SVD/PCA from the source-function matrix. Held-out targets were random linear combinations of the same four latent source atoms. A small target-support set estimated coefficients; scoring used the full probe grid.

## Results
The discovered basis beat a matched-rank random orthonormal basis in **24/24 trials**. Median normalized MSE by family:

| Family | Discovered basis | Random basis | Polynomial degree-5 |
|---|---:|---:|---:|
| Smooth | 0.0338 | 1.7325 | 1.8610 |
| Piecewise | 0.0230 | 1.8304 | 0.7690 |
| Mixed | 0.0911 | 1.5203 | 10.8547 |
| Oscillatory | 0.0526 | 1.6581 | 1.1155 |

## Interpretation
This supports a narrow claim: **source observations can reveal a reusable function-space subspace that helps represent new mixtures from the same latent family.** It is not evidence of discovering general computational atoms. The latent target family is shared by construction, PCA is an established method, and target support is used to fit coefficients. It does not generate neural-network weights or test arbitrary unseen semantics.

## Required next controls
Use independent latent families for source and target, random and shuffled source libraries, equal source/target query budgets, a tuned RBF/kernel baseline, and a held-out semantic family whose primitives are not in the source span. Preserve per-seed raw rows and preregister thresholds before any confirmatory run.
