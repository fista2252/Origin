# Experiment 09 exact paired-inference audit

Date: 2026-12-17

## Result

A deterministic, exhaustive group-level sign-flip analysis shows a support-specific pattern in the existing pair-family comparison of `trained_compiler` against `opus_bayes`.

| Support | Mean paired group delta (compiler − Opus) | Compiler wins | Exact sign-flip p | Holm p | Leave-one-group-out mean range |
|---|---:|---:|---:|---:|---:|
| 32 | +0.00011282315149736164 | 7/12 | 0.93408203125 | 0.93408203125 | [-0.0003900279094313959, +0.00029850916977407525] |
| 64 | −0.00022431182971407838 | 11/12 | 0.0078125 | 0.015625 | [-0.0002648962266864127, −0.0001899353336488988] |

Secondary exact sign tests:
- Support 32: 7 negative / 5 positive group deltas; two-sided p=0.7744140625; Holm p=0.7744140625.
- Support 64: 11 negative / 1 positive; two-sided p=0.00634765625; Holm p=0.0126953125.

All 12 group-level deltas are preserved in `results.json`. Negative values favor the trained compiler.

## Interpretation

The 64-label condition shows a small but directionally consistent advantage over the Opus Bayesian comparator in this particular pair-family dataset. The result survives exact group-level sign-flip inference, exact sign testing, Holm correction across the two support conditions, and every leave-one-group-out sensitivity check.

The 32-label condition does not show a reliable advantage. Its mean is slightly unfavorable to the compiler, and the leave-one-group-out range crosses zero.

This is a useful qualification, not a new model capability result. There are only 12 task groups; the inferential unit is the group. Sign-flip inference assumes group-level sign exchangeability/symmetry under the null. These tests do not establish broad task-family generalization.

## Reproduction status and limitation

The source CSV was fetched in full from main and identified by Git blob SHA `fe6b45bf3b56f819ba167a3fce6d0dc04f94157d`. The exact 4096 sign assignments per support were enumerated in the analysis runtime. A standard-library Python implementation and unit tests have been committed, but this session did not have a local repository checkout/CSV filesystem on which to execute that committed script. A clean-checkout run remains required before marking the artifact-level reproduction gate fully closed.

This audit is independent of the previously disputed percentile-bootstrap intervals. It neither validates nor replaces those intervals.

## Scientific boundary

Experiment 09 uses support labels, selects donor models, and fits a target interaction head. It is few-shot donor composition/adaptation. It is not strict H1, which requires complete target-weight synthesis without target examples, target anchors, or target updates. It says nothing directly about pruning or distillation.

## Decision

Preserve the 32-label null/unstable result and the 64-label support-specific positive result. Do not generalize beyond this pair-family setting. The next higher-value empirical step is the predesigned five-bank confirmatory donor replication with bank-level inference, not another resampling of this single donor bank. Strict H1 remains gated on a verified public lineage corpus and must be tested separately.
