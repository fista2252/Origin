# ORIGIN research handoff — independent pair influence audit

Updated 2026-12-16. This research-only branch is based on main commit `6a5cb7d60c7142c099a1cedc4b66fbe724558ca9`. Main is immutable for this work: do not modify, merge, or force-push it. Historical research handoff: [CODEX_HANDOFF.md on research/codex-handoff-45-46](https://github.com/fista2252/Origin/blob/research/codex-handoff-45-46/CODEX_HANDOFF.md).

## Current scientific boundary

- Strict H1 means zero-target-information weight-only synthesis. H1 remains unsupported, not disproven.
- Experiment 09 is few-shot donor composition: target labels select donors and fit an interaction head. It is not H1, pruning, or distillation.
- Experiment 09 has 12 pair groups, two paired task seeds (40109, 40111), nested 32/64 support budgets, and one shared donor bank.
- The 96/96 pair/triple pass result is conditional on one synthetic source bank; saturating stress passed only 5/32.

## Evidence ledger: pair comparator uncertainty and influence

Source CSV: `main:experiments/09_donor_compiler/results.csv`, blob SHA `fe6b45bf3b56f819ba167a3fce6d0dc04f94157d`.

A prior deterministic 50,000-replicate cluster/nested bootstrap audit found:

| Support | Mean group delta (compiler − Bayesian) | Group-cluster 95% interval |
|---:|---:|---:|
| 32 | +0.00011282315149736164 | [-0.000709367614939022, +0.0012714166114980582] |
| 64 | -0.00022431182971407840 | [-0.0003484220428637924, -0.00009786513738472736] |

This branch independently reproduced those point estimates and bootstrap bounds from the frozen CSV (1,408 rows). The independently implemented nested 32-label upper endpoint differed only at floating-point roundoff in the final decimal.

New leave-one-group-out audit (no new model scoring):

| Support | Full mean delta | Range after omitting any one group | Sign stable? |
|---:|---:|---:|---|
| 32 | +0.00011282315149736164 | [-0.00039002790943139584, +0.0002985091697740752] | No |
| 64 | -0.00022431182971407840 | [-0.00026489622668641273, -0.00018993533364889886] | Yes |

At 32 labels, omitting pair group `4-5` flips the mean to -0.0003900; the positive full mean is not a stable directional result. At 64 labels, all 12 leave-one-group-out means remain negative, a small conditional within-bank advantage. Neither result estimates donor-bank variation because there is only one bank.

Reproduction artifacts:
- `audits/donor_pair_leave_one_group_audit/leave_one_group_audit.py`
- `audits/donor_pair_leave_one_group_audit/test_leave_one_group_audit.py`
- `audits/donor_pair_leave_one_group_audit/README.md`

## Decision and next discriminating experiment

Do not claim a general donor compiler win. Keep the 32-label comparator result inconclusive and influence-sensitive. The 64-label result is robust to deleting any one of the observed pair groups but remains conditional on one source bank.

Next: replicate the frozen pair comparison with at least three independently trained donor banks and fresh target groups; keep task groups and seeds nested within bank and include bank-level uncertainty. If new banks cannot be produced with free bounded compute, stop and retain the conditional claim rather than multiplying within-bank seeds.

After that, return to strict H1/H2 only with verified public checkpoint lineages and a zero-target-information synthesis boundary. Compare homogeneous target-family training, heterogeneous auxiliary populations, retrieval, valid aligned interpolation, and structure-destroyed controls at matched target exposure and compute.

## Standing rules

Public/licensed data only; no paid compute or external spending; no private-sample reconstruction or secrets; avoid oversubscription and preserve memory headroom. Do not execute untrusted model repositories. Keep synthesis, adaptation, pruning, and distillation separate. Never modify main, merge, force-push, change repository settings, or auto-approve a PR.
