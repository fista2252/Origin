# ORIGIN CPU compiler experiment

The compiler emitted a standalone weighted computation graph for each of 72 held-out tasks. Every model attained test NMSE ≤ 0.01. The compiler selected the correct two donors in all 72 tasks and recovered the operation in 66. In six sums it selected the more flexible product head. Standalone models averaged 0.000222 NMSE and took a median 1.28 ms to construct after a shared fit of 22.8 ms. The original callable donors achieved better error and lower construction and inference times when available at deployment.

## Protocol

Eight smooth, multivariate scalar primitives were standardized over the four-dimensional input domain. Each task applied a sum, product with additive terms, or tanh to two primitives with continuous coefficients. The 28 unordered primitive pairs were divided into 10 training, six validation, eight test and four reserve pairs before test execution. Every primitive occurs in at least one training pair. There were 24 validation tasks on seed 404 and 24 test tasks for each of seeds 101, 202 and 303. Each test seed contained one task for every combination of held-out pair and operation. The compiler received 32 input-output examples for each new task. Evaluation used 1,024 other points sampled uniformly from the same domain. NMSE is mean squared prediction error divided by evaluation target variance. The reserve split was left unused in this experiment.

The shared donor library approximated each callable from 20,736 sampled inputs, with all eight donors labeled at each input. Gauss–Legendre quadrature fit normalized Legendre coefficients up to total degree 10. Coefficients below 0.0002 in magnitude were pruned. The library stores 6,128 coefficient slots, of which 1,935 are nonzero. The compiler searches all 28 pairs and the three operations. A batched least-squares solve fits sum and product. An inverse tanh fit and two safeguarded Gauss–Newton steps fit the tanh head. A complexity penalty ranks heads using support residuals. The compiler emits two learned scalar readouts and one operation head. Inference factors the four-coordinate basis into two two-coordinate bases to reduce intermediate allocations.

## Frozen test results

Construction times are median milliseconds for fitting and emitting the in-memory model. Inference times are medians across tasks of three warm runs on 1,024 inputs. Timing uses one numerical compute thread and excludes process startup and disk writes. Coefficient counts include the donor matrices needed for inference, including zero slots stored in those matrices. The callable control also requires the original donor implementation.

| Method | Tasks at NMSE ≤ 0.01 | Mean NMSE | Build ms | Inference ms | Median coefficients |
| --- | ---: | ---: | ---: | ---: | ---: |
| Compiled donor model | 72/72 | 0.000222 | 1.278 | 1.082 | 623.5 |
| Shuffled donors, same compiler | 0/72 | 1.003 | 1.148 | 1.295 | 681.5 |
| Ridge over donor outputs | 24/72 | 0.304 | 0.569 | 20.357 | 6,137 |
| Ridge over donors and quadratic terms | 0/72 | 0.233 | 0.763 | 21.653 | 6,173 |
| Affine-adjusted training-task retrieval | 0/72 | 0.636 | 3.060 | 1.243 | 1,001 |
| Direct polynomial ridge | 0/72 | 0.558 | 0.341 | 0.332 | 36 |
| Direct 48-hidden-unit MLP | 1/72 | 0.357 | 62.207 | 0.643 | 289 |
| Search with original callable donors | 72/72 | 1.42 × 10⁻²¹ | 0.690 | 0.282 | 3 head coefficients |
| Oracle program with learned donors | 72/72 | 0.000198 | 0.064 | 1.103 | 623.5 |

Compiled models had median NMSE 0.000136 and worst NMSE 0.000931. Mean NMSE by operation was 0.000201 for sum, 0.000274 for product and 0.000191 for tanh. In the six extra product heads, adding an interaction slightly improved support fit for sums with approximate donors. The retrieval index required 229 ms after donor fitting. Polynomial ridge tuning on validation took 427 ms and selected degree 3 with penalty 3. The MLP has a fixed budget of 300 L-BFGS iterations per task. The learned donor library requires 165,888 source labels. The timing prices these labels as local synthetic callable evaluations. Acquisition would depend on the source models used in deployment.

## Standalone replay

The example is a held-out product task, `test-101-015`. The compressed checkpoint is 3,490 bytes and carries 480 coefficients. Its test NMSE is 1.8114 × 10⁻⁶. Reload gave bit-identical predictions within the benchmark process. The isolated CLI generated a `(1024, 1)` output matching this result. Median in-memory NPZ serialization and deserialization took 0.46 and 0.58 ms in a separate 25-run microbenchmark. NumPy is the only runtime dependency.

```powershell
python -I model.py test/example_weights.npz test/example_inputs.npy test/example_predictions.npy
```

Run the benchmark with NumPy and SciPy installed.

```powershell
python experiment.py --split validation
python experiment.py --split test
```

## Scope

The experiment tests new combinations from known donors under a supplied operation grammar. Benchmark functions are smooth and queried on a dense four-dimensional grid. Results leave open the effects of larger libraries, wrong or incomplete operations, noisy observations, donor acquisition costs and higher-dimensional models. Exact callable search is the stronger option when those functions are deployable. The weighted artifact demonstrates deployment from source I/O and a small target support set when a copy of the source implementation is unavailable.
