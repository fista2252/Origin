# Donor compiler: paired, lineage-clustered comparator audit

Date: 2026-12-16. Scope: secondary reproducibility/statistical audit of the already-frozen Experiment 09; no new training, no test-set tuning, no change to the original protocol.

## Question
Do the two published pair-task conditions support a repeatable advantage over the independent Bayesian quadratic comparator once the true resampling unit is the target donor group rather than each seed/support row?

## Frozen audit method
- Input: `experiments/09_donor_compiler/results.csv` from main, blob SHA `fe6b45bf3b56f819ba167a3fce6d0dc04f94157d`.
- Include only `pair` family and support sizes 32 and 64.
- Compare `trained_compiler` against `opus_bayes`. The pair target is within the Bayesian comparator's quadratic basis; do not use this comparison to claim triple-task superiority.
- For each target group and method, average the two predeclared task-seed NMSE rows. Form paired group deltas: trained compiler minus Opus Bayes. Negative favors the compiler.
- Resample whole target groups with replacement, preserving paired method values and both task seeds within a group. Use 50,000 bootstrap replicates, percentile 2.5/97.5 endpoints, Python `random.Random(20261216)`.
- Report mean group delta, median group delta, number of groups favoring compiler, and percentile interval. No row-level bootstrap and no claim that 12 groups represent independent donor-bank replications.
- Integrity criteria: exactly 12 groups per support condition, exactly two task seeds per group/method, no missing pairs. The audit must fail closed otherwise.

## Results
Recomputed from the raw CSV:
- Pair / 32 labels: compiler mean NMSE 0.0075123554; Opus Bayes 0.0073995323. Mean paired group delta +0.0001128232; median group delta -0.0000361152; compiler lower in 7/12 groups; 95% cluster-bootstrap percentile interval [-0.0007140808, +0.0012848751]. No clear advantage.
- Pair / 64 labels: compiler mean NMSE 0.0059493963; Opus Bayes 0.0061737081. Mean paired group delta -0.0002243118; median group delta -0.0002096294; compiler lower in 11/12 groups; 95% cluster-bootstrap percentile interval [-0.0003474359, -0.0000963031]. Conditional evidence of a small advantage at 64 labels.

## Interpretation and limits
The 32-label result does not establish compiler superiority over this strong independent comparator. At 64 labels, the paired difference is consistently favorable but small in absolute NMSE. Both support conditions reuse the same trained donor bank, and groups are not independent source-population replications. Therefore this is conditional within-bank evidence, not population-level replication and not evidence for strict H1 weight-only synthesis. Experiment 09 still uses target labels and donor composition/head fitting: it is few-shot model construction. It is not weight-only synthesis, pruning, or distillation.

Triple-task comparisons against Opus Bayes are not treated as fair decisive evidence because the comparator's supplied quadratic basis omits the triple interaction. Link-task baseline selection is exploratory and excluded from confirmatory claims. No source training or target scoring was performed in this audit.
