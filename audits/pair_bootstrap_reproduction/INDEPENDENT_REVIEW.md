# Independent review of the Experiment 09 bootstrap reproduction

Date: 2026-12-18

## Scope

Reviewed the committed standard-library implementation at
`audits/pair_bootstrap_reproduction/clustered_audit.py`, its machine-readable
`results.json`, the reproduction report, the canonical median correction,
the original H1 definition, and the main V1 evaluation checklist.

This is a code/protocol review, not a second execution of the script.

## Findings

1. The implementation checks for exactly 12 target groups per support, exactly
   two rows per method/group, and the expected task seeds 40109 and 40111.
   It verifies paired seed sets before calculating each group-level delta.
2. The bootstrap resamples the 12 group deltas, not the 24 individual
   task-seed rows. This is the correct stated resampling unit for the
   conditional target-group comparison.
3. The reported percentile endpoints use sorted indices 1,250 and 48,750
   for 50,000 replicates. This matches the documented frozen algorithm.
4. The result is conditional on one reused synthetic donor bank. Resampling
   target groups cannot estimate between-donor-bank variability. The narrow
   64-label interval therefore must not be read as evidence that the result
   generalizes to new donor populations.
5. The implementation does not test strict H1: the compared compiler uses
   target labels and fits a target-specific interaction head. This remains
   few-shot composition/adaptation, not zero-target-information weight-only
   synthesis.

## Decision

No implementation defect was found in the reviewed pairing and bootstrap
logic. The prior report's caveat is essential and should remain prominent.
Do not spend another run repeating this bootstrap. The next discriminating
test is a preregistered replication with at least three independently
generated donor banks and fresh target groups, with bank as the top-level
resampling unit (or a hierarchical bootstrap over banks then groups).

Freeze bank-generation seeds, donor lineage separation, target-group seeds,
support levels, comparator, exclusions, and decision threshold before scoring.
Retain retrieval, aligned interpolation, and simple statistical baselines.
If the effect does not replicate across banks, archive the within-bank
finding as conditional and stop scaling this method.

## Evidence classification

- Reproducibility/code review: completed from committed source and records.
- New model training or scoring: none.
- Strict H1 evidence: none.
- Adaptation/composition evidence: existing Experiment 09 only.
- Pruning/distillation evidence: separate tracks; not evaluated here.
- Main branch: not modified.
