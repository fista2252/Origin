# Blind primitive-discovery benchmark: preflight specification

## Purpose
Test whether a system can infer reusable computational primitives from black-box behavior, rather than receiving the operator vocabulary in advance.

## Critical distinction
This commit is a **baseline preflight**, not a completed blind-discovery experiment. It establishes task families and a conventional MLP reference. The discoverer has not yet been implemented or scored. The evaluator knows the target functions; a future discoverer must not receive their names, source, or oracle implementation.

## Hidden task families
1. Smooth special function: Bessel J0 over a continuous domain.
2. Discrete arithmetic: (7*n + 3) mod 11 over held-out integers.
3. Sequence operation: scalar-query softmax attention over four key/value pairs, with temperature 0.7.

The modular task deliberately includes unseen integers from the same finite range. A later test must also include extrapolation to a disjoint integer range; interpolation and extrapolation must not be conflated.

## Baseline protocol
- MLP: StandardScaler followed by a 64-64 tanh MLPRegressor, Adam, early stopping, fixed training budget.
- Five independent seeds per task; 15 total trials, submitted concurrently with 15 workers.
- Bessel: 256 training points in [-8,8], dense 2,001-point test grid in [-10,10].
- Modular: 256 sampled training integers from [0,2048); all remaining integers held out.
- Attention: 3,000 training and 3,000 independent test examples; each example has q, four keys and four values.
- Report test MSE, parameter count, convergence iterations and execution time. The present script reports MSE, iterations and execution time; architecture parameter count is fixed by construction and can be derived from the sklearn model.

## Fair comparison requirements for the actual discovery gate
The discoverer receives only query access and a fixed query budget, not target names, code, training-generation source, or the hidden evaluator. It may propose new primitives, but every proposed primitive must include a complete executable definition and cost ledger:
- trainable parameters;
- serialized constants and tables;
- peak memory;
- FLOPs per call;
- implementation description length (report exact source bytes and a declared coding scheme; do not claim true Kolmogorov complexity).

Compare against:
1. MLP baselines at matched query budgets and tuning budgets.
2. Generic symbolic regression with a preregistered public grammar.
3. An oracle symbolic baseline with the correct operator family supplied (explicitly labelled an upper bound / cheating control).
4. A lookup-table baseline with full storage and interpolation costs charged.

## Win gate
A discovery method only wins if, on held-out and extrapolation tests, it:
- beats the MLP on predictive error under a preregistered tolerance;
- has lower total description length under the same encoding rules;
- uses fewer measured FLOPs and no hidden state/table budget;
- recovers a reusable primitive that transfers to at least one second task/domain without being told the operator name.

A single toy pass is evidence for that benchmark only, not proof of general ORIGIN capability.

## Anti-leakage
Keep target generators and evaluator separate from the discoverer process. Freeze query budgets, seeds, scoring and stopping rules before the discoverer sees the oracle. Log every query. No access to evaluator source or target names until scoring is complete.

## Current status
Preflight only. No blind discoverer result exists yet.
