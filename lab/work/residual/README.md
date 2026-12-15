# Affine residual links on the ORIGIN transfer bank

Run `python work/residual/evaluate.py` from the package root with NumPy installed. The confirmation verifies `frozen.json` before fitting, uses the inherited transfer donor bank recipe, and writes `rows.csv` and `summary.json`. The two methods run with two numerical threads.

The original transfer compiler is unchanged. The extension retains its selected model as a candidate and adds an affine term plus either log-cosh or tanh of a single learned donor index. Those two shapes accommodate unequal asymptotic slopes and a bounded nonlinear correction, respectively. Both shapes are considered on every episode using the same inputs as the original method. A support-only criterion selects the donor group, arity, and final response. The solvers receive the learned bank and 32 input/output probes. They receive no donor identities for the target, arity, family name, coefficients, or query labels.

Three fresh seeds and four donor groups per arity produce 12 episodes per condition. Each arity uses groups disjoint from the earlier transfer pilot and confirmation. Within each matched set, all three response families share the same probes, queries, donors, coefficients, and bias. Each model predicts 1,024 independently drawn queries. Query targets are evaluated after all predictions are sealed by SHA-256. NMSE is mean squared error divided by query target variance, with a pass threshold of 0.01. The benchmark is synthetic, noiseless, and in-domain on a single bank. The 12 episodes per condition represent four donor groups.

Asymmetric softplus subtraction is the transfer pilot failure examined on fresh episodes. The linear-plus-tanh condition is a representability control with a response in the new odd candidate family. Arctan is a bounded retention control on the matched inputs. The true softplus subtraction is absent from the candidate library.

| Matched condition | Original pass | Residual pass | Original median NMSE | Residual median NMSE |
| --- | ---: | ---: | ---: | ---: |
| Pair asymmetric | 1/12 | 12/12 | 0.0170476 | 0.0000067 |
| Triple asymmetric | 1/12 | 12/12 | 0.0428794 | 0.0000135 |
| Pair linear plus tanh | 12/12 | 12/12 | 0.0042987 | 0.0000002 |
| Triple linear plus tanh | 12/12 | 12/12 | 0.0045660 | 0.0000002 |
| Pair arctan | 12/12 | 12/12 | 0.0000388 | 0.0000388 |
| Triple arctan | 12/12 | 12/12 | 0.0000611 | 0.0000611 |

Exact donor-group recovery on asymmetric targets changed from 12/12 to 8/12 for pairs and stayed at 12/12 for triples. Median episode fitting time across conditions was 163–189 ms for the original solver and 211–254 ms for the extension, with the bank already fitted.

The sealed prediction SHA-256 was `2197d423c78c9fdf54a9c50fd9521244c789f68f7fe6153d0d8ebae58954197c`.
