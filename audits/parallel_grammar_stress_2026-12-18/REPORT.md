# ORIGIN parallel grammar stress batch — 64 trials

## Executive result

- **64 total trials:** 48 discoverer trials (3 methods × 8 functions × 2 seeds) plus 16 MLP reference trials.
- Discoverers ran with up to 24 concurrent workers; MLP references with 16 workers.
- Python 3.13.5, NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0.
- Discovery batch wall time: 0.721 s; MLP batch wall time: 4.099 s; combined measured batch time: 4.820 s (excluding setup/serialization).
- This is a **grammar-conditioned synthetic stress test**, not blind primitive discovery, not neural weight generation, and not strict H1.

## Scoreboard

Status is calculated across both seeds. GREEN requires test NMSE ≤ 0.01 and extrapolation NMSE ≤ 0.01 for both seeds. YELLOW requires test NMSE ≤ 0.05 for both seeds but misses the GREEN gate. RED means at least one seed has test NMSE > 0.05.

| Task | Math search | Behavioural | MDL | MLP |
|---|---:|---:|---:|---:|
| poly_interaction | YELLOW | RED | GREEN | RED |
| cubic_cross | RED | GREEN | GREEN | RED |
| radial_gaussian | YELLOW | YELLOW | YELLOW | RED |
| periodic_mix | YELLOW | YELLOW | YELLOW | RED |
| rational_surface | YELLOW | YELLOW | YELLOW | YELLOW |
| piecewise_relu | YELLOW | YELLOW | YELLOW | YELLOW |
| absolute_surface | RED | RED | YELLOW | RED |
| multiplicative_wave | YELLOW | YELLOW | YELLOW | YELLOW |

## What looks good

- MDL recovered polynomial-interaction and cubic-cross functions with near-machine-precision test and wider-domain errors in both seeds.
- Behavioural selection also recovered cubic-cross to near machine precision.
- MDL and behavioural methods achieved useful in-domain approximations on several other tasks, including radial Gaussian, piecewise-ReLU, periodic, and rational surfaces.
- On these synthetic cases, compact feature programs often used 3–7 coefficients versus 4,417 MLP coefficients.

## What looks bad

- Absolute-value surface defeated all three discoverers under the current feature-selection methods; the MLP also struggled.
- Multiplicative-wave extrapolation was poor for every method, including the MLP. Good in-domain fit did not imply wider-domain generalization.
- Periodic and radial targets looked acceptable in-domain for some methods but extrapolation remained weak.
- Mathematical search missed the exact cubic-cross and polynomial structures in its limited candidate subset/validation selection.
- Behavioural probing consumed 224 oracle calls versus 160 for the other discoverers. Query use is below the 224 cap but not perfectly matched.

## Interpretation and limits

The supplied feature bank includes polynomials, trigonometric functions, absolute values, ReLU, Gaussian and rational-like features. The experiment therefore asks whether three selection strategies can recover useful compositions from a known vocabulary. It does **not** show that they invent unknown primitives.

Target generators and discovery algorithms were in the same Python process; exact numeric oracle query logs were not preserved. The two-seed checks are small. MLP and discoverer tuning budgets are not fully matched. Description-byte values are rough proxies; FLOPs and peak memory were not measured. No total-cost win is established.

## Next discriminating experiment

Move target generators into a separate evaluator process, expose only a strict query API, retain exact numeric query logs, freeze identical query/tuning budgets, add targets whose core operations are absent from the grammar, and score transfer to a different semantic family. Add measured FLOPs, memory, full source/runtime bytes, and a lookup baseline. Do not claim primitive discovery until these gates pass.

## Reproduction

Run `python run_batch.py` in an environment with NumPy, SciPy and scikit-learn. The script writes `results.json`. The checked-in CSV contains the 64 per-seed result rows from this execution.