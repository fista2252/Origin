# Experiment 09 pair-comparator leave-one-group-out audit

Date: 2026-12-16. Deterministic re-analysis only; no model training, target scoring, or new benchmark observations.

## Frozen question and method

Does the small paired advantage of the donor compiler over the Opus Bayesian quadratic comparator at 64 support labels depend on one of the 12 pair-task groups? Is the 32-label comparison's positive mean similarly concentrated?

- Source: `main:experiments/09_donor_compiler/results.csv`, Git blob `fe6b45bf3b56f819ba167a3fce6d0dc04f94157d`.
- Population: 12 fixed pair groups; paired task seeds 40109 and 40111 within each group; one shared donor bank.
- Delta: trained-compiler NMSE minus Opus Bayesian NMSE; negative favors compiler.
- Unit: first average the two paired seed deltas within each group; then calculate the equally weighted mean across 12 groups.
- Sensitivity: recompute that mean after omitting each group in turn. This is a deterministic influence diagnostic, not a confidence interval and not a substitute for independent donor-bank replication.
- No new scoring or tuning. No result-dependent exclusions.

## Results

| Support labels | Full mean group delta | Leave-one-group-out range | Sign stable across all 12 omissions? |
|---:|---:|---:|---|
| 32 | +0.00011282315149736164 | [-0.00039002790943139584, +0.0002985091697740752] | No |
| 64 | -0.00022431182971407840 | [-0.00026489622668641273, -0.00018993533364889886] | Yes |

At 32 labels, omitting group `4-5` changes the mean to -0.0003900; without that group, the mean favors the compiler. Omitting any other group leaves the mean positive. The 32-label result is therefore highly sensitive to one task group and should not be described as a stable comparator win/loss.

At 64 labels, all 12 leave-one-group-out means remain negative, between -0.0002649 and -0.0001899. This supports a small within-bank paired advantage across the observed groups, but does not address donor-bank uncertainty, new task families, or external validity. The 64-label effect is small in absolute NMSE.

## Interpretation boundary

Experiment 09 consumes target labels to select donors and fit an interaction head. This audit concerns few-shot composition only. It is not strict H1 weight-only synthesis, pruning, or distillation. The donor-bank count is one; repeated seeds and support sizes do not create independent banks. Do not promote this result to a general claim.

## Reproduction

From repository root:

```sh
python audits/donor_pair_leave_one_group_audit/leave_one_group_audit.py
python -m unittest audits.donor_pair_leave_one_group_audit/test_leave_one_group_audit.py
```

Only Python standard library is required. The script checks the 1,408-row source CSV and pins its known Git blob SHA in the output metadata. The source hash is verified by the repository reference, not recalculated from CSV bytes by this script.

## Next discriminating experiment

Run the same frozen pair comparison with at least three independently trained donor banks and fresh target groups, keeping task groups and seeds nested under bank in the analysis. A bank-clustered interval must include bank-level variation. If independent bank replication is unavailable, keep the 64-label finding explicitly conditional on the single observed bank. Strict H1 still requires a separate lineage-disjoint, zero-target-information experiment.
