# SFS-003 — Nonlinear held-out composition stress test

**Status: NEG for the current linear-plus-pairwise-product atom representation; exploratory only.**

## Question
Does a PCA-discovered source-function basis, expanded with pairwise products, compose into held-out nonlinear functions better than conventional support-fitted baselines?

## Run
16 concurrent CPU trials: four source families (smooth, piecewise, mixed, oscillatory) crossed with four held-out operators (product, max, tanh of a mixture, absolute difference). Each trial used 16 source functions, 96 input probes, noise 0.02, and 12 target support observations. The discovered representation used four PCA components plus all pairwise component products. Controls were an equal-column random feature dictionary, degree-9 polynomial regression, and fixed-bandwidth RBF kernel ridge regression. All methods used the same target support points.

## Results
Median normalized MSE by held-out operator:

| Operator | Discovered + products | Random features | Polynomial | RBF kernel |
|---|---:|---:|---:|---:|
| Product | 0.1393 | 3.6670 | 0.8792 | 0.0895 |
| Max | 1.8549 | 17.1040 | 2.7264 | 0.0816 |
| tanh mixture | 1.4433 | 9.1275 | 4129.3498 | 0.0620 |
| Absolute difference | 15.5380 | 33.2467 | 48616.7378 | 0.4880 |

The discovered representation beat RBF in only **2/16** trials.

## Interpretation
The discovered basis is better than random features here, but it does **not** beat a conventional RBF baseline on nonlinear held-out composition. Adding pairwise products is insufficient for max, nonlinear mixing, and absolute-difference tasks. This is a useful negative result: reusing a source-derived basis is not equivalent to discovering a compositional substrate with robust generalisation.

## Limitations and next test
The RBF bandwidth and regularisation were fixed rather than tuned, and the source families were synthetic. Next compare tuned kernel methods, symbolic regression/program synthesis, and a learned compositional grammar under a frozen budget. Do not promote H2 based on this run.
