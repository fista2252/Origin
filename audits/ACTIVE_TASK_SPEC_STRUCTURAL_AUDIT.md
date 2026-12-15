# Active task specification — independent structural reproducibility audit

Date: 2026-12-15. Scope: source-level and exhaustive finite-domain audit of `research/active-task-specification` at its observed head `78268f0cfcd32de99240343648610bcf0064883`. This is NOT a full rerun of the 4,608-row experiment and is NOT a new model-construction result.

## Frozen source inspected

- `experiments/active_task_specification/run.py`, blob SHA `8d119dcc4f64f0cc1447f89e586e7d1f2b2a4bcd`.
- `README.md` and `summary.json` on the same branch.
- Existing protocol description: 8 Boolean inputs; 256 possible inputs; 112 candidate linear threshold functions; 96 seeded trials; 128 query and 128 held-out evaluation inputs per trial; 4/8/16 query budgets; 0% and 10% response noise.
- The experiment is an active task-identification/querying method. It uses target-specific answers and is therefore explicitly outside strict H1/H2 zero-target-information weight synthesis.

## Independent checks executed

A fresh deterministic script rebuilt the 56 three-feature majority rules and their complements from the source's integer formula, enumerated all 256 Boolean inputs, and checked the candidate function table.

| Check | Result |
|---|---:|
| Candidate prediction matrix | 112 × 256 |
| Distinct candidate functions | 112 |
| Ordered disjoint-triple XOR cases checked | 560 |
| XOR cases represented by any candidate | 0 |
| Assertions | all passed |

The XOR check verifies the advertised out-of-library construction is genuinely outside the finite candidate set for every disjoint triple pair, rather than only for sampled pairs.

## Source-level methodological note

The Bayesian update uses `expected_noise = max(0.02, flip)`. Thus even the nominal 0%-noise condition uses a 2% likelihood floor. This is a defensible smoothing choice, but it should be stated in the protocol and treated as part of the algorithm, not mistaken for a literal noiseless posterior. The README's qualitative findings remain conditional on the implemented smoothed update.

The source also asserts the 4,608-row count and accuracy bounds, but this audit did not execute the full 96-trial script or independently regenerate its summary. The existing branch reports a second full run matching all measurement rows except timing; that remains a source-reported result, not reproduced here.

## Decision

- Supported by this audit: candidate library cardinality and distinctness; exhaustive disjoint-XOR out-of-library property.
- Not independently verified here: reported adaptive/fixed/passive accuracy, noise robustness, runtime, and all 4,608 row values.
- Classification: active task identification with target feedback, not weight-only synthesis, adaptation of weights, pruning, or distillation.
- No evidence from this audit changes H1/H2. Do not use this experiment as support for strict zero-update model construction.

## Next discriminating experiment

If continuing this separate active-query line, freeze an explicit 2% likelihood floor ablation (0% floor vs 2% floor) and evaluate on an expanded, held-out rule grammar, with an abstention/rejection control for out-of-library targets. Keep target answers and query budget identical. Report coverage and accepted error, not accuracy alone. Do not prioritize this over obtaining a provenance- and license-audited real checkpoint corpus for H1.

## Resource and integrity record

- Public/synthetic finite-domain inputs only; no external data, paid compute, or secrets.
- CPU work was limited to a 112 × 256 Boolean matrix and 560 XOR checks.
- No full training or scoring run was performed.
- Main observed at `6a5cb7d60c7142c099a1cedc4b66fbe724558ca9`; no main write was attempted.
