# Independent rerun: Experiment 09 paired group bootstrap

Date: 2026-12-17. This is a bounded statistical reproducibility audit, not a new model experiment.

## Question
Does the frozen 50,000-resample paired target-group bootstrap reproduce the published intervals after the corrected group medians are used?

## Frozen inputs and method
- Input: main `experiments/09_donor_compiler/results.csv`, Git blob SHA `fe6b45bf3b56f819ba167a3fce6d0dc04f94157d`.
- Include pair family, supports 32 and 64, methods `trained_compiler` and `opus_bayes`.
- Groups sorted lexicographically; each group/method must contain exactly seeds 40109 and 40111.
- Average the two task-seed NMSEs within each group and method. Delta = trained compiler minus Opus Bayes; negative favors compiler.
- 50,000 bootstrap replicates, each resampling 12 whole group deltas with replacement; Python `random.Random(20261216)`; percentile endpoints at sorted indices 1,250 and 47,500.
- The script resets the same seeded RNG independently for each support condition, matching the frozen reference implementation's placement of RNG initialization.
- No model training, test selection, or score tuning.

## Execution and limitation
The full CSV was retrieved from the public main-branch file endpoint and parsed to verify the 24 ordered group deltas. The bootstrap calculation was independently executed in Python using those extracted deltas. The committed script is the reproducible full-CSV runner. This environment did not provide a checked-out repository, so the committed script itself was not invoked against a local CSV file; the exact source Git blob SHA was verified through the GitHub file metadata. The local CSV SHA-256 is therefore intentionally not claimed.

## Decision rule
- Integrity: 12 groups and two paired task seeds per group/method for each support.
- Compare new intervals with the previously published intervals. Any discrepancy is a reproduction failure until the reference output is explained. Do not silently choose one interval.
- Correct medians must match the separate median-correction artifact.
- Interpretation remains conditional within one donor bank; this cannot establish independent-bank replication or strict H1.

## Classification
This is a few-shot donor-composition comparator audit. It is not strict weight-only synthesis, adaptation, pruning, or distillation.
