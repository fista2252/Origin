# Second-architecture covariance pruning replication

## Result
The precommitted directional criterion passed on a fresh split and a different hidden width (48 vs 96 in the earlier digits study). Across three teacher seeds, empirical full-source activation covariance reduced mean held-out teacher-logit NMSE relative to the exact isotropic-Gaussian ReLU Gram at both budgets:

| Hidden units | Isotropic NMSE | Empirical full NMSE | Relative reduction | Per-seed wins |
|---:|---:|---:|---:|---:|
| 12 | 0.120978 | 0.109339 | 9.62% | 3/3 |
| 24 | 0.031072 | 0.027368 | 11.92% | 2/3 |

At width 12, empirical 128-row calibration averaged 0.122409 (worse than isotropic); at width 24 it averaged 0.031837 (also slightly worse). Random and magnitude controls were substantially worse in mean NMSE at both budgets. Teacher test accuracy was 96.89%, 96.89%, and 96.67% for seeds 8117, 8123, and 8129.

## Scope
This is evidence that input-distribution-aware functional selection transfers to a second hidden width and independent split on the same public dataset. It remains a small three-seed experiment on one dataset. Readout coefficients are fit to teacher logits on source training inputs, so this is source-data-assisted pruning/readout distillation—not pure weight-only construction. No target/test data enters construction. It does not support H1/H2.

## Execution
Protocol and runnable script were committed before the three confirmatory seeds were run. Python CPU execution used one Torch thread. The raw 30-row measurements are in `raw_rows.csv`; aggregate values are in `results.json`. A clean-checkout replay remains outstanding. The execution took approximately 0.54 seconds after data preparation in the recorded runtime.

## Decision
Keep this pruning method as a modest supporting technique. Do not divert ORIGIN's primary research budget from strict H1/H2. Next useful test is a second genuinely different dataset and architecture with an independently frozen protocol, but only if it answers a concrete compression/usefulness question. H1 still requires a lineage-verified checkpoint population and complete zero-update generated targets.
