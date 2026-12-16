# Experiment 09 nested uncertainty audit

Date: 2026-12-16. Deterministic re-analysis of the public frozen CSV; no new model training or benchmark scoring.

## Question

How sensitive is the pair-task comparison between the few-shot donor compiler and the independent Bayesian quadratic comparator to the resampling unit?

The frozen protocol has 12 pair-task groups, two task seeds per group (40109, 40111), nested 32/64 support budgets, and one shared donor bank. The two task seeds are paired observations within each group, not 24 independent target groups. Both support budgets reuse group and seed identities.

## Point estimates

Delta = trained-compiler NMSE minus Opus Bayesian NMSE; negative favors the compiler.

| Support | Mean of 12 group means | Median of 12 group means | Compiler wins among 24 rows |
|---|---:|---:|---:|
| 32 | +0.00011282315149736164 | -0.00010363487821026971 | 16/24 |
| 64 | -0.00022431182971407840 | -0.00024553263340871406 | 18/24 |

## Bootstrap sensitivity

50,000 percentile replicates; deterministic uint32 Mulberry32; seed 20261216 + support; linear percentile interpolation.

| Support | Group-cluster 95% interval | Nested seed-sensitivity 95% interval |
|---|---:|---:|
| 32 | [-0.000709367614939022, +0.0012714166114980582] | [-0.0008813296210531793, +0.0017529121211158727] |
| 64 | [-0.0003484220428637924, -0.00009786513738472736] | [-0.0003866962565932769, -0.00007627161589584754] |

Group-cluster resampling draws 12 groups and retains each group's two-seed mean. Nested sensitivity resampling draws groups, then two seed observations within each sampled group. The nested interval is a sensitivity diagnostic only: two seeds are too few to estimate a broad seed population. Both intervals condition on one donor bank and cannot estimate donor-bank uncertainty.

## Decision

- 32 labels: both intervals cross zero; no clear advantage over the Bayesian comparator.
- 64 labels: both intervals remain below zero; a small conditional within-bank advantage is present in this synthetic pair-task family.
- No independent donor-bank replication, broad task generalization, or H1 evidence is established.
- Experiment 09 uses target labels to select donors and fit an interaction head. It is few-shot composition, not strict weight-only synthesis, pruning, or distillation.

## Reproduction

From repository root:
python audits/donor_pair_nested_bootstrap_audit/nested_bootstrap_audit.py
python -m unittest audits/donor_pair_nested_bootstrap_audit/test_nested_bootstrap_audit.py

The script uses only the Python standard library. Source CSV blob SHA: fe6b45bf3b56f819ba167a3fce6d0dc04f94157d.

## Next step

Replicate the pair comparison with at least three independently trained donor banks and fresh target groups. Keep donor bank as an additional uncertainty level. Strict H1 still requires lineage-disjoint public checkpoints and zero target information at synthesis.
