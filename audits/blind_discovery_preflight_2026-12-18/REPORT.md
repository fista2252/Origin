# Blind-discovery preflight results

## Execution
- 3 task families, 5 seeds each, 15 MLP trials total.
- 15 worker threads; Python 3.13.5, NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0.
- This is a baseline preflight only. No blind primitive discoverer was scored.

## MLP results

| Task | Median test MSE | Min | Max |
|---|---:|---:|---:|
| Bessel J0 | 7.7947e-2 | 7.2501e-2 | 1.4573e-1 |
| Modular arithmetic | 10.1823 | 9.9603 | 10.2965 |
| Softmax attention (T=0.7) | 0.03051 | 0.02695 | 0.03318 |

## Interpretation
- The MLP approximates the smooth Bessel and attention functions with moderate error under this fixed architecture and budget.
- It performs very poorly on the modular task: median MSE 10.18. This exposes a useful stress case for discontinuous/discrete structure.
- These results are sensitive to architecture, optimization, input scaling and sample budget. They are not a claim that MLPs cannot represent these functions.
- Exact oracle implementations score zero error by construction, but that is a cheating upper bound, not a discovery result.

## Next
Implement a query-limited discoverer in a separate process. Hide the target names and source; log all queries; compare its proposed executable primitives against the same MLP, generic symbolic, oracle and lookup baselines. Add disjoint-range modular extrapolation and transfer tests before declaring a win.
