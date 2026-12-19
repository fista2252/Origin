# Three-discoverer exploratory benchmark — 18 Dec 2026

## Scope and honest status

Ran three query-limited program-selection strategies against three synthetic black-box functions: (1) mathematical-program search, (2) behavioural/invariance probing, and (3) an MDL-scored candidate selector. Nine primary runs and six transfer runs completed on CPU in Python 3.13.5, NumPy 2.3.5, SciPy 1.17.0.

**This is exploratory grammar-conditioned identification, not a valid blind primitive-discovery win.** All three strategies shared a hand-specified candidate grammar that already contained the relevant structures: affine remainder, a quadrature average of cos(x sin(theta)), and normalized-exponential weighted sums. The target generators and discoverers were run in the same Python runtime (the discoverers called an oracle wrapper, but there was no process isolation). Query logs recorded tags, counts and shapes, not every numeric query. These limitations are material and are not waived by the low errors.

## Primary results

| Hidden family | Method | Selected program | Oracle queries | Test MSE | Additional test |
|---|---|---|---:|---:|---:|
| Bessel-like scalar | Mathematical search | quadrature average, 16 nodes | 128 | 1.13e-28 | disjoint x range MSE 2.04e-19 |
| Bessel-like scalar | Behavioural/invariance | quadrature average, 128 nodes | 200 | 9.19e-33 | disjoint x range MSE 1.95e-32 |
| Bessel-like scalar | MDL selector | quadrature average, 8 nodes | 128 | 3.68e-7 | disjoint x range MSE 3.04e-3 |
| Modular arithmetic | Mathematical search | (7n+3) mod 11 | 256 | 0 | disjoint integer range MSE 0 |
| Modular arithmetic | Behavioural/invariance | (7n+3) mod 11 | 272 | 0 | disjoint integer range MSE 0; period probe found 11 |
| Modular arithmetic | MDL selector | (7n+3) mod 11 | 256 | 0 | disjoint integer range MSE 0 |
| Four-item weighted set | Mathematical search | normalized exponential weighted sum, T=.7 | 200 | 0 | — |
| Four-item weighted set | Behavioural/invariance | normalized exponential weighted sum, T=.7 | 240 | 0 | permutation/key-shift residuals <= 4.5e-16 |
| Four-item weighted set | MDL selector | normalized exponential weighted sum, T=.7 | 200 | 0 | — |

## Transfer tests

The same program families were refit on two new targets: a modular rule (5n+2) mod 13 and a six-item normalized-exponential weighted sum at temperature 1.1.

| Transfer target | Method | Oracle queries | Transfer MSE |
|---|---|---:|---:|
| New modular rule | Mathematical search | 256 | 0 |
| New modular rule | Behavioural/invariance | 272 | 0; period probe found 13 |
| New modular rule | MDL selector | 256 | 0 |
| Six-item weighted set | Mathematical search | 200 | 0 |
| Six-item weighted set | Behavioural/invariance | 240 | 0; permutation/key-shift residuals <= 3.4e-16 |
| Six-item weighted set | MDL selector | 200 | 0 |

## Comparison with prior MLP preflight

The earlier MLP medians were Bessel 0.07795, modular 10.1823, and four-item attention 0.03051. The program candidates are dramatically better on these synthetic functions, but this is **not a matched comparison**: query counts, candidate prior knowledge, tuning budgets, and implementation costs differ. The MLP was not evaluated on the new transfer tasks or disjoint-range tests.

## What this actually tells us

1. A compact executable program can beat a fixed MLP on functions with strong exact structure when the right program family is already available.
2. The behavioural method's invariance probes recovered useful diagnostics for the weighted-set rule and its period probes found the two modular periods. These are empirical signatures, not proofs of arbitrary-function equivalence.
3. The MDL selector traded accuracy for shorter candidate descriptions on the scalar task; its 8-node quadrature had much worse extrapolation than the 16/128-node alternatives. The current bit score is only a proxy, not a validated common code.
4. None of these runs demonstrates automatic invention of a new primitive, neural architecture generation, neural weight synthesis, or strict H1.

## Required next experiment before any discovery claim

Move the evaluator/oracle into a separate process and the discoverers into separate processes; expose only a bounded query API; log the exact numeric inputs and outputs; freeze candidate grammar, budgets, stopping rules and code-length encoding before scoring. Add out-of-grammar targets and adversarial counterexamples. Compare all methods with matched queries and tuning, a public generic symbolic baseline, a labelled oracle upper bound, and a fully costed lookup baseline. Require transfer to a genuinely different target family, not merely a new parameterization of a supplied template.

## Execution checks

- Python 3.13.5; NumPy 2.3.5; SciPy 1.17.0.
- 9 primary runs + 6 transfer runs completed.
- All discoverer query counts were <= 300.
- Assertions passed for modular parameter recovery, period detection, attention transfer, and query-budget enforcement.
- No paid compute or external data used.
