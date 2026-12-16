# ORIGIN research handoff — current branch snapshot

Updated 2026-12-16. This branch is an audit-only child of main. Historical review instructions and branch map remain at [research/codex-handoff-45-46/CODEX_HANDOFF.md](https://github.com/fista2252/Origin/blob/research/codex-handoff-45-46/CODEX_HANDOFF.md). Main is not to be modified, merged, or force-pushed by this work.

## Current verified context

- Main's canonical roadmap is docs/HANDOFF.md; main has no root CODEX_HANDOFF.md.
- The original strict H1 is zero-target-information weight-only synthesis. H1 remains unsupported, not disproven.
- Experiment 09 is few-shot donor composition: target labels select donors and fit an interaction head. It is not strict H1, pruning, or distillation.
- Experiment 09 raw CSV on main has 1,408 rows, 12 pair groups, two paired task seeds (40109, 40111), nested support budgets (32/64), and one shared donor bank.
- Historical 96/96 pair/triple pass claims are conditional on one synthetic source bank; saturating stress passed only 5/32.

## New evidence ledger: donor pair uncertainty audit

Source: main experiments/09_donor_compiler/results.csv, blob SHA fe6b45bf3b56f819ba167a3fce6d0dc04f94157d.

Delta is trained-compiler NMSE minus Opus Bayesian comparator NMSE; negative favors compiler.

| Support | Mean group delta | Median group delta | Compiler wins / 24 |
|---|---:|---:|---:|
| 32 | +0.00011282315149736164 | -0.00010363487821026971 | 16 |
| 64 | -0.00022431182971407840 | -0.00024553263340871406 | 18 |

50,000 deterministic bootstrap replicates, seed 20261216 + support:

| Support | Group-cluster 95% | Nested seed-sensitivity 95% |
|---|---:|---:|
| 32 | [-0.000709367614939022, +0.0012714166114980582] | [-0.0008813296210531793, +0.0017529121211158727] |
| 64 | [-0.0003484220428637924, -0.00009786513738472736] | [-0.0003866962565932769, -0.00007627161589584754] |

Interpretation: no clear advantage at 32; small conditional within-bank advantage at 64. The nested interval is a sensitivity diagnostic, not a well-powered estimate of seed-population uncertainty. Both intervals condition on one donor bank. No H1 claim follows.

Reproduction files:
- audits/donor_pair_nested_bootstrap_audit/README.md
- audits/donor_pair_nested_bootstrap_audit/nested_bootstrap_audit.py
- audits/donor_pair_nested_bootstrap_audit/test_nested_bootstrap_audit.py
- audits/donor_pair_nested_bootstrap_audit/results.json

## Next discriminating experiment

Repeat the frozen pair comparison with at least three independently trained donor banks and fresh target groups; resample at group and donor-bank levels. If that advantage does not replicate, archive it as a one-bank result and move on. Strict H1 remains the priority after public checkpoint lineage verification: at least five source lineages, three held-out target lineages, no target anchors/examples/selection/BN calibration/updates, with retrieval, valid aligned interpolation, PCA/ridge, homogeneous and heterogeneous generators.

## Standing rules

No paid compute or external spending. Public/licensed data only. Do not execute untrusted model repository code. Bounded CPU, preserve RAM headroom. Keep weight-only synthesis, adaptation, pruning, and distillation separate. Never modify main, merge, force-push, change settings, or auto-approve a PR.
