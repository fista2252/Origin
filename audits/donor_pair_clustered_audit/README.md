# Independent clustered audit of the donor compiler

**Date:** 2026-12-16  
**Scope:** Re-analysis of frozen Experiment 09 raw rows. No new training or test-dependent tuning.

## Why this audit
The 1,408 CSV rows are not 1,408 independent tasks. The two task seeds within a group share donor identities, and the 32/64 support conditions are nested. This audit uses the target donor group as the resampling unit and preserves paired method comparisons.

## Frozen comparison
For the pair family only, compare `trained_compiler` with `opus_bayes`. The Bayesian comparator's quadratic basis is appropriate for pair targets. Average the two task seeds within each group, then bootstrap the 12 paired group deltas (50,000 replicates; seed 20261216). Full method, seed and integrity rules are in [PROTOCOL.md](PROTOCOL.md); runnable stdlib-only code is [clustered_audit.py](clustered_audit.py).

## Results

| Pair support | Compiler mean NMSE | Opus Bayes mean NMSE | Mean paired group delta (compiler − Bayes) | Groups compiler lower | 95% cluster-bootstrap interval |
|---|---:|---:|---:|---:|---:|
| 32 | 0.00751236 | 0.00739953 | +0.00011282 | 7/12 | [-0.00071408, +0.00128488] |
| 64 | 0.00594940 | 0.00617371 | −0.00022431 | 11/12 | [-0.00034744, −0.00009630] |

Exact machine-readable values are in [results.json](results.json). Input was the main-branch raw CSV at blob `fe6b45bf3b56f819ba167a3fce6d0dc04f94157d`.

## Decision
At 32 labels, there is no clear compiler advantage over the independent Bayesian quadratic comparator. At 64 labels, a small, consistent within-bank advantage appears. The absolute difference is only about 2.24e-4 NMSE. Both support conditions reuse the same trained donor population; 12 groups therefore do not provide independent donor-bank replications. Do not generalize this to new donor populations.

Triple-task Opus comparisons are not decisive because its declared quadratic basis omits the triple interaction. This audit does not alter the frozen Experiment 09 result or claim strict H1. The donor compiler uses target support labels and fits a task-specific head; it is few-shot construction, not weight-only synthesis. It is also not pruning or distillation.

## Execution boundary
The analysis was computed directly from the complete GitHub CSV using a deterministic JavaScript implementation of the same group bootstrap. The committed Python script is the reproducible reference implementation; it was not executed in this environment. No new model training, external data download or paid compute occurred.
