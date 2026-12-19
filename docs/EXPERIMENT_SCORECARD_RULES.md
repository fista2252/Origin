# ORIGIN experiment scorecard rules

Use this scorecard for every synthetic discovery batch. Freeze the rules before running the scored trials.

## Required fields per trial
- Experiment ID, target family ID (hidden from discoverers where applicable), method, seed.
- Query budget and actual oracle query count.
- Train, validation, in-domain test, and out-of-domain extrapolation error.
- Normalized MSE (NMSE): MSE divided by target variance on the corresponding evaluation domain.
- Model/program size: trainable coefficients, serialized constants, source bytes, and lookup/table bytes.
- Runtime, peak memory, and measured FLOPs or a clearly marked unavailable value.
- Selected primitives/program, exact query log, and failure diagnostics.

## Per-seed status thresholds
Evaluate in-domain and extrapolation separately. Apply the worst seed, not the average.

| Status | Rule |
|---|---|
| GREEN | Both seeds have test NMSE ≤ 0.01 AND extrapolation NMSE ≤ 0.01. |
| YELLOW | Both seeds have test NMSE ≤ 0.05, but the GREEN gate fails. |
| RED | Either seed has test NMSE > 0.05, or the run is invalid/unstable. |
| NOT SCORED | Protocol violation, missing raw evidence, target leakage, or missing required measurements. |

A task-level GREEN is only a pass on that benchmark. It is not evidence of general primitive discovery.

## Method-level comparison rules
1. Compare all methods on the same target instances, seeds, training observations, query ceiling, validation set, and stopping budget.
2. Report per-seed rows plus median, worst seed, and confidence intervals where sample size permits. Never hide a failed seed behind a mean.
3. Report extrapolation separately. Do not call an in-domain fit generalization.
4. Count all costs: trainable parameters, constants, lookup tables, source/runtime description bytes, FLOPs, peak memory, wall time, and oracle queries. Zero trainable parameters does not mean zero cost.
5. Include MLP, linear/ridge, public-grammar symbolic regression, oracle upper-bound (labelled CHEATING), and fully costed lookup baselines where relevant.
6. A discoverer only earns a primitive-discovery claim if the evaluator is isolated, target source/name are hidden, exact query inputs/outputs are logged, the proposed primitive is executable, and it transfers to a different semantic family outside the supplied grammar.
7. Keep H1 strict zero-target-information weight synthesis separate from adaptation, pruning, distillation, and synthetic function identification.

## Visual legend
- 🟢 GREEN: passed both accuracy and extrapolation gates on every seed.
- 🟡 YELLOW: useful in-domain approximation, but generalization/cost gate incomplete.
- 🔴 RED: failed predictive gate or unstable.
- ⚪ NOT SCORED: insufficient evidence or protocol breach.

## Current batch caveat
The 18 Dec 2026 64-trial grammar stress batch is exploratory. The candidate vocabulary was supplied, the target and discoverers shared a Python runtime, query budgets were not perfectly matched, exact query logs were not retained, and FLOPs/peak memory were not measured. Its colours must not be interpreted as blind-discovery evidence.