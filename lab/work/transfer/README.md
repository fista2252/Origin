# ORIGIN transfer to a new donor bank

Run `python work/transfer/evaluate.py` from the package root with NumPy installed. Use `--pilot` to reproduce development. The confirmation command verifies the frozen evaluator, solver, runtime, and dependencies against `frozen.json`. It also verifies the original adaptive compiler and runtime against their earlier freeze. It writes raw episode rows, grouped results, and an isolated replay archive.

## Protocol

The benchmark supplies eight newly designed scalar donor functions of four inputs on `[-1, 1]^4`. They include trilinear, cubic, rational, logarithmic, square-root, and mixed trigonometric terms. Each donor uses a degree-12 sparse Legendre approximation fitted from 38,416 black-box scalar observations at tensor Gauss–Legendre nodes. The compiler has access to sampled donor outputs through the fitted bank. It never reads the source formulas or their target coefficients. An independent set of 4,096 inputs measures approximation error for all eight donors.

Every episode provides 32 target input/output probes. The 1,024 clean query inputs and targets are drawn separately. Query labels are computed only after all predictions are sealed with SHA-256. Solvers receive the same donor bank, probe inputs and labels. They receive no target metadata, including how many donors were used. Pilot and confirmation use distinct exact donor groups and random seeds, the same new bank, and different aperiodic links. The pair and triple conditions each use eight distinct groups drawn from the one bank, with three draws of target coefficients and input samples per group and condition. Reported episode counts do not imply 24 independent donor groups.

Pair sums and pair sines calibrate transfer of the original dictionary. Pair arctan, softsign and a Gaussian-shaped bump use hidden links outside the frozen dictionary. Triple tanh tests the two-donor limit with a known link, and triple arctan varies both arity and link. Each signed coefficient has magnitude sampled uniformly from 0.75 to 1.55. All conditions are synthetic, noiseless, and in-domain.

The frozen baseline invokes the existing adaptive compiler with only the bank replaced. The second method first runs that compiler, then screens sparse two- and three-donor indices by linear and quadratic fits. It estimates index direction and a regularized low-order polynomial on a bounded coordinate. The support-only information criterion chooses among this family, sparse affine or tanh fits, and the frozen candidate. Its formulas do not contain the test arctan, softsign, or bump as explicit candidates. The input RBF baseline fits a Gaussian kernel on raw inputs and selects its length scale and ridge penalty by analytic leave-one-out support error. It does not use the donor bank.

All methods are scored by mean squared error divided by query target variance. An episode passes at NMSE ≤ 0.01. Construction starts with the shared bank already fitted and includes all program search. Inference is measured for 1,024 queries, including donor evaluation where applicable. The experiment configures two numerical threads.

## Confirmation results

| Condition | Frozen pass | Sparse index pass | Input RBF pass | Sparse median NMSE | Sparse max NMSE | Sparse exact donor group | Sparse median construction |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pair sum | 24/24 | 24/24 | 4/24 | 1.14e-7 | 5.65e-7 | 24/24 | 2.7 ms |
| Pair sine | 24/24 | 24/24 | 0/24 | 2.95e-7 | 1.34e-6 | 24/24 | 20.6 ms |
| Triple tanh | 0/24 | 24/24 | 0/24 | 1.28e-7 | 4.85e-7 | 24/24 | 177.1 ms |
| Pair arctan | 4/24 | 24/24 | 0/24 | 3.52e-5 | 2.20e-4 | 20/24 | 173.4 ms |
| Pair softsign | 0/24 | 24/24 | 0/24 | 8.73e-4 | 1.85e-3 | 13/24 | 168.9 ms |
| Pair bump | 2/24 | 24/24 | 0/24 | 1.14e-4 | 2.77e-4 | 20/24 | 219.1 ms |
| Triple arctan | 0/24 | 24/24 | 0/24 | 5.85e-5 | 5.09e-4 | 24/24 | 194.8 ms |

The measured total was 168/168 for sparse index, 54/168 for frozen, and 4/168 for input RBF. The largest held-out donor approximation NMSE was 3.36e-7. Training the eight Legendre approximations together took 0.048 s. Median query inference ranged from 0.57 to 0.86 ms across sparse-index conditions.

The confirmation links are compatible with the bounded-coordinate prior. For scalar index `z`, the three unknown test links were `2*arctan(z)/pi`, `z/(1+abs(z))`, and `exp(-z**2)*(1+0.18*z)`. Numerical transfer here gives evidence for these shape classes under this data-generating setup. Passing prediction error also allows surplus donors. The softsign program recovered the exact two-donor group in 13/24 episodes despite passing all 24 query tests.

The pilot used `1/(1+z**2)` and `softplus(z)-softplus(-0.5*z)` on separate compositions and seeds. Sparse index passed 8/8 on the first pair link, 2/8 on the asymmetric pair, and 0/8 on the asymmetric triple. Frozen passed 0/8, 2/8 and 0/8 respectively. The asymmetric link has nonzero, unequal tail slopes and lies outside the bounded-head prior. For all eight asymmetric triple episodes, sparse index recovered the true three donors and chose an affine head, with median query NMSE 0.03659. The pilot and confirmation share the same sampling distributions. The change in link shape limits any inference about wider transfer.

## Standalone replay

The first confirmation episode of each arctan arity is exported at an index fixed before scoring. Unzip `standalone_example.zip` to a clean folder and run the corresponding command in that folder.

```text
python -I transfer_model.py pair_arctan_weights.npz pair_arctan_inputs.npy pair_arctan_replayed.npy
python -I transfer_model.py triple_arctan_weights.npz triple_arctan_inputs.npy triple_arctan_replayed.npy
```

The experiment verifies bitwise identity between in-process and isolated CLI predictions. Each archive contains learned coefficients and the independent NumPy runtime, with no access to the original donor library or the 32 target labels during replay.

| Episode | Weight file | Numerical coefficients | Query NMSE |
|---|---:|---:|---:|
| Pair arctan, donors 0 and 1 | 1,687 bytes | 166 | 4.00e-5 |
| Triple arctan, donors 0, 1 and 4 | 2,072 bytes | 308 | 4.64e-5 |
