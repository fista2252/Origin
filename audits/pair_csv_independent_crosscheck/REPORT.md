# Experiment 09 pair CSV independent cross-check

Date: 2026-12-17

## Classification

Independent parser cross-check of existing Experiment 09 data. This is not new model training, a new target sample, independent donor-bank replication, or strict H1.

## Frozen source

- Repository: `fista2252/Origin`
- Ref: `main`
- Path: `experiments/09_donor_compiler/results.csv`
- Git blob SHA: `fe6b45bf3b56f819ba167a3fce6d0dc04f94157d`
- Rows: 1,408 data rows plus header
- Selected methods: `trained_compiler`, `opus_bayes`
- Selected family: `pair`
- Support: 32 and 64
- Per-group task seeds: 40109 and 40111
- Aggregation unit: the 12 pair groups; first average the two task seeds within each method/group, then compute trained_compiler minus opus_bayes.

## Independent cross-check

The CSV was fetched directly from the pinned main ref and parsed independently in JavaScript (separate implementation from the committed Python audit). Each group/method cell was checked for exactly two rows with seeds 40109 and 40111.

| Support | Groups | Mean paired delta | Median paired delta | Compiler-favorable groups |
|---|---:|---:|---:|---:|
| 32 | 12 | +0.00011282315149736192 | -0.00010363487821026971 | 7/12 |
| 64 | 12 | -0.00022431182971407838 | -0.00024553263340871406 | 11/12 |

Negative delta favors the compiler.

Observed group-delta ranges:
- 32 labels: [-0.0019297230495464862, 0.0056441848217136945]
- 64 labels: [-0.0006024532864310535, 0.00022211653698159944]

These values exactly match the canonical point estimates already recorded in `research/pair-audit-median-correction` and `research/canonical-pair-audit-protocol`. This independently confirms CSV selection, seed pairing, group aggregation, means, medians, and win counts.

## What this does and does not establish

The 64-label paired result is favorable within this one donor bank and these 12 pair groups. The 32-label result has a positive mean despite a slightly negative median and only 7/12 wins; it is not robust evidence of a broad advantage. Neither support condition is an independent donor-bank replication.

This experiment uses target support labels and a fitted interaction head. It is few-shot donor composition/adaptation, not strict H1 weight-only synthesis. It is not pruning or distillation.

## Bootstrap status

This cross-check does not rerun or certify the 50,000-resample Python bootstrap. The existing `research/pair-bootstrap-reproduction-audit` reports small interval discrepancies between the historical published intervals and its rerun. Treat the rerun script's intervals as the current reproducibility-audit output, not as evidence that the old published intervals were reproduced. A clean-checkout execution of that script and tests remains desirable.

## Decision

- Accept the corrected point estimates as independently cross-checked against the pinned raw CSV.
- Retain the bootstrap discrepancy as an open reproducibility note; do not overwrite historical values.
- Do not promote the Experiment 09 result to H1.
- Next discriminating empirical action: execute the already-frozen five-bank hierarchical design, including the paired initialization clone, shared within-bank inputs and minibatch schedule, bank-specific support/query streams, and artifact hashes. Score only after the full manifest is frozen. The bank is the inferential unit.
- In parallel, strict H1 remains blocked on a license- and lineage-verified public checkpoint corpus. Do not substitute the donor compiler experiment.

## Limitations

The GitHub connector supplied the exact CSV text and blob SHA, but this run did not have a local repository checkout or Python execution environment. The independent JavaScript aggregation was executed in the tool runtime; no standalone local script was run. No raw model weights were loaded and no target model was trained.
