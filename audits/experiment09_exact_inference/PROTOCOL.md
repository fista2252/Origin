# Experiment 09 exact paired-inference audit — frozen protocol

Date: 2026-12-17. This is a secondary statistical audit of an existing few-shot donor-composition experiment, not a new model experiment and not strict H1.

## Question
Are the observed paired query-NMSE differences between `trained_compiler` and `opus_bayes` consistent across the 12 pair task groups at support sizes 32 and 64, without relying on the disputed percentile-bootstrap implementation?

## Frozen input and pairing
- Input: main-branch `experiments/09_donor_compiler/results.csv`.
- Expected Git blob SHA: `fe6b45bf3b56f819ba167a3fce6d0dc04f94157d`.
- Include only rows where family=pair, support in {32,64}, and method in {trained_compiler,opus_bayes}.
- Pair by support, group, and seed; require exactly seeds 40109 and 40111 for each method in each group.
- Within each group, average each method's two task-seed NMSEs, then define delta = trained_compiler mean - opus_bayes mean. Negative favors trained_compiler.
- Inferential unit is the task group (12 groups), not the 24 episode rows. Support conditions are analyzed separately.

## Primary inference
Enumerate all 2^12 sign assignments of the 12 group deltas. Compute the two-sided exact sign-flip p-value for the absolute observed mean group delta. This is an exact conditional randomization calculation under the group-level sign-exchangeability/symmetry null; it is not assumption-free and does not repair task-group dependence beyond the chosen unit.

## Secondary robustness
- Exact two-sided binomial sign test on the count of negative group deltas (ties excluded; no ties expected).
- Leave-one-group-out range of the mean group delta.
- Holm adjustment across the two support-specific p-values, separately for the primary sign-flip tests and secondary sign tests.

## Decision rules
- Do not call a support condition a robust directional win if its primary Holm-adjusted p-value is >= 0.05 or its leave-one-group-out mean range crosses zero.
- Report effect size, all group deltas, and both support conditions regardless of outcome.
- No threshold or method selection based on these outcomes.
- This audit does not change the original Experiment 09 gate, does not certify its disputed bootstrap intervals, and does not establish H1. The compiler uses support labels and fitted interaction heads; it is few-shot composition/adaptation.

## Reproduction
Run `python audits/experiment09_exact_inference/audit.py experiments/09_donor_compiler/results.csv`. Standard library only. The script checks the exact Git blob identity only when supplied the corresponding Git blob SHA via `--expected-git-blob`; local SHA-256 is always recorded. Run `python -m unittest discover -s audits/experiment09_exact_inference -p 'test_*.py'`.

No model weights are deserialized and no model code is executed.
