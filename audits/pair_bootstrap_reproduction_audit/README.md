# Experiment 09 pair-bootstrap reproduction audit

Date: 2026-12-16. This is a reproducibility audit of existing raw results, not new model training or scoring.

## Finding

The corrected 12-group deltas and point estimates in `research/pair-audit-median-correction` are internally consistent. However, re-executing the published 50,000-resample percentile bootstrap algorithm with Python `random.Random(20261216)` over those exact 12 deltas does **not** reproduce the confidence intervals published in the earlier `research/donor-pair-clustered-audit` results JSON and protocol.

| Support | Published interval | Re-executed interval |
|---|---:|---:|
| 32 labels | [-0.0007140808, 0.0012848751] | [-0.0007095082, 0.0012771495] |
| 64 labels | [-0.0003474359, -0.0000963031] | [-0.0003470143, -0.0000970574] |

The re-execution uses the corrected group deltas, lexicographically sorted group IDs, 50,000 replicates, and seed 20261216. The exact values are recorded in the Python output. Means, medians and group-win counts match the corrected audit.

The discrepancy is small and does not change the qualitative interpretation: no clear advantage at 32 labels; a small conditional within-bank advantage at 64 labels. It does mean the old intervals should not be cited as reproduced. The earlier audit's protocol, script and JSON need a single canonical regeneration from the frozen CSV before the intervals are treated as final.

## Reproduction boundary

- Raw source: main `experiments/09_donor_compiler/results.csv`, blob SHA `fe6b45bf3b56f819ba167a3fce6d0dc04f94157d`.
- Input population: 12 pair-task target groups at each support size, two paired task seeds (40109, 40111), methods `trained_compiler` and `opus_bayes`.
- Resampling unit: whole target group; method pairing and both task seeds remain together.
- Bootstrap: 50,000 percentile replicates; Python `random.Random(20261216)`; 2.5% and 97.5% indexed endpoints.
- This is conditional on one donor bank. It is not independent donor-bank replication and is not strict H1.

## Classification

Experiment 09 is few-shot donor composition with target labels and fitted interaction heads. It is not strict weight-only synthesis, pruning, or distillation. The pair-task comparison is only a comparator audit within the pair family.

## Command

```sh
python audits/pair_bootstrap_reproduction_audit/recompute.py
```

No new neural training, paid compute, external spending, or private data was used. The script is committed for exact full-CSV reproduction; this run independently executed the stated bootstrap loop on the corrected 12-group deltas extracted from the frozen CSV and verified the 1,408-row source file via GitHub.
