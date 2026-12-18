# Teacher-weight Gaussian covariance prior — follow-up to 45–46

Exploratory CPU-only pruning of a known teacher, not strict H1 or new semantic synthesis. Four fresh split seeds, 12 trained teachers, six methods, three widths: 216 correlated comparison rows. Three focused tests and three fixed exports replayed (maximum absolute logit discrepancy 1.43e-14). Parent full suite not run. Candidate uses a salience-weighted covariance heuristic, not identification of true data covariance. All analytic methods use no original examples at compression time. Privileged calibration comparator gets 256 unlabeled training examples. Cancer dataset is a public benchmark, not clinical validation.

| 32 units | Isotropic logit NMSE | Random prior | Full weight prior | Real calibration | Full prior balanced accuracy |
|---|---:|---:|---:|---:|---:|
| Digits MLP | .021108 | .020665 | .015041 | .002333 | 96.68% |
| Digits CNN | .270063 | .286404 | .246666 | .028106 | 83.84% |
| Cancer MLP | .000696 | .001086 | .000725 | .000389 | 95.90% |

**Gate failed:** required >=10% lower mean logit NMSE against isotropic and random prior in every configuration and accuracy within one point of isotropic. Digits MLP passed, CNN improved only 8.7% against isotropic, cancer worsened ~4.2%. Real calibration wins fidelity across all three. No independent external replication or novelty claim. 32-unit dense CNN has 2378 scalars versus compact original 1024, so is not compression; MLP digits 2378 vs 9482, cancer 1026 vs 4098. Selection/fit timing excludes Gram formation and source training; no lifecycle claim.

Reproduce: install requirements, run python -m unittest test_metric -v; sha256sum -c FREEZE.sha256; python run.py 6201 (repeat 6207,6213,6219); python replay.py. Aggregate results included; original per-seed rows and model/probe NPZ files in companion ZIP. Reused circuit code from 45–46. Local freeze not public preregistration. Deprioritize further covariance heuristics unless an independent reason emerges; prioritize genuinely information-bearing construction or real pretrained adapter evaluation. Do not merge automatically.
