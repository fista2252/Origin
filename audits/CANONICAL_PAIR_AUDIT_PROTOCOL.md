# Cross-branch canonicalization audit: Experiment 09 pair statistics

Date: 2026-12-16
Base: main at the repository default branch when this branch was created.
Scope: documentary/provenance audit only. No new model training, scoring, bootstrap execution, or dataset download.

## Question

After the 16 December median correction, do the published audit protocol, result artifact, and current handoff all describe the same canonical pair-task statistics?

## Sources inspected

- `docs/ORIGINAL_HYPOTHESES.md`, `docs/JOURNEY.md`, `docs/V1_CHECKLIST.md`, `docs/HANDOFF.md`, and `docs/PROGRESS.md` on main.
- `CODEX_HANDOFF.md` on `research/codex-handoff-45-46`.
- `audits/donor_pair_clustered_audit/PROTOCOL.md` on `research/donor-pair-clustered-audit`.
- `audits/pair_audit_median_correction/README.md`, `results.json`, and `verify_pair_audit_medians.py` on `research/pair-audit-median-correction`.
- Branch search returned 25 research branches across two pages; relevant heads were inspected by their named paths where available.

## Finding: correction is not propagated to the original audit protocol

The median-correction branch correctly reports the medians of the 12 paired group deltas:

| Pair support | Canonical median |
|---|---:|
| 32 labels | -0.00010363487821026971 |
| 64 labels | -0.00024553263340871406 |

Its README explicitly says the earlier 50,000-draw bootstrap intervals are not re-certified by that correction.

However, the original `research/donor-pair-clustered-audit/audits/donor_pair_clustered_audit/PROTOCOL.md` still contains the superseded medians:

- 32 labels: -0.0000361152
- 64 labels: -0.0002096294

Those are individual group deltas, not the median of all 12 group deltas. The correction branch's README and results JSON are therefore the current corrected point-estimate record; the older protocol must be treated as historically preserved but superseded for medians.

The corrected branch does not rewrite history on the earlier branch. This is acceptable if the supersession is explicit and all future summaries point to the correction.

## Canonical point-estimate ledger

Input CSV: `experiments/09_donor_compiler/results.csv`, main blob SHA `fe6b45bf3b56f819ba167a3fce6d0dc04f94157d`.

| Pair support | Compiler mean NMSE | Opus Bayes mean NMSE | Mean paired delta | Median paired delta | Compiler lower groups |
|---|---:|---:|---:|---:|---:|
| 32 | 0.0075123554383543616 | 0.007399532286856998 | +0.00011282315149736192 | -0.00010363487821026971 | 7/12 |
| 64 | 0.005949396267461035 | 0.006173708097175114 | -0.00022431182971407838 | -0.00024553263340871406 | 11/12 |

The corrected median values above are taken from the correction branch's machine-readable results artifact, whose verifier uses `statistics.median`.

## Bootstrap status

The earlier cluster-bootstrap intervals remain historical, unverified-by-rerun evidence in this audit. The correction README explicitly does not certify them. This cycle did not execute the Python bootstrap reference implementation and does not upgrade those intervals to independently reproduced results.

## Scientific interpretation

- 32 labels: no clear advantage over the Bayesian comparator.
- 64 labels: small conditional within-bank advantage in this synthetic pair-task setting.
- Both conditions reuse one donor bank and the same target-group collection; this is not independent donor-population replication.
- Experiment 09 uses target support labels, donor composition, and a fitted interaction head. It is few-shot model construction, not strict H1 zero-update weight synthesis, pruning, or distillation.
- H1 remains unsupported, not disproven.

## Decision

1. Use the correction branch's README/results JSON as the canonical median record.
2. Preserve the older audit branch unchanged as historical evidence; do not silently rewrite it.
3. Do not cite the old protocol's median values in future summaries.
4. Before claiming the bootstrap interval has been reproduced, run the committed reference script against the exact CSV blob and preserve stdout, Python version, command, and input hash.
5. The next high-information empirical test remains independent donor-bank replication, not another resampling of the same bank. Use at least three independently trained donor banks, new target groups, identical pair support, and the same fair Bayesian comparator. Cluster uncertainty at donor-bank then target-group level.

## Limitations of this cycle

This was a repository cross-branch audit. It did not run the CSV verifier or bootstrap implementation because no local repository/runtime was available through this execution. No new numerical measurements were generated.
