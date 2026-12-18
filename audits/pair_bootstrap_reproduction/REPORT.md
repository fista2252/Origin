# Independent reproduction: Experiment 09 paired group bootstrap

Date: 2026-12-18

## Question

Does the previously reported 50,000-resample target-group bootstrap reproduce from the canonical Experiment 09 pair rows after the independent median correction?

## Frozen inputs and method

- Input: `experiments/09_donor_compiler/results.csv` from `main`, Git blob SHA `fe6b45bf3b56f819ba167a3fce6d0dc04f94157d`.
- Source size: 1,408 CSV data rows.
- Included rows: family=`pair`; support in {32,64}; methods `trained_compiler` and `opus_bayes`.
- Pairing unit: 12 target groups per support condition; each group contains task seeds 40109 and 40111 for each method.
- Group delta: mean compiler NMSE across the two seeds minus mean Opus Bayes NMSE across the same two seeds.
- Bootstrap: resample the 12 group deltas with replacement, 12 draws per replicate, 50,000 replicates, Python `random.Random(20261216)`; percentile endpoints at sorted indices 1,250 and 48,750.
- No model training, target-data access, or new model scoring.

## Results

| Support | Compiler mean NMSE | Opus Bayes mean NMSE | Mean paired delta | Median group delta | Compiler lower groups | 95% percentile interval |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 0.0075123554 | 0.0073995323 | +0.0001128231515 | -0.0001036348782 | 7/12 | [-0.0007095081689, +0.0012771494722] |
| 64 | 0.0059493963 | 0.0061737081 | -0.0002243118297 | -0.0002455326334 | 11/12 | [-0.0003470143012, -0.0000970573981] |

The 32-label interval crosses zero. The 64-label interval excludes zero in favor of the compiler, but the effect is small and conditional on this one reused synthetic donor bank.

## Reproduction boundary and execution note

The source CSV was retrieved from GitHub and independently parsed in a JavaScript runtime. All 1,408 rows were counted; the selected cells were checked for exactly 12 groups and complete two-seed pairing for both methods at both support levels. The 24 group deltas were then passed to Python 3.13.5, where the exact frozen bootstrap algorithm and seed were executed for 50,000 replicates.

The repository script `clustered_audit.py` is included as a standalone standard-library reproduction command. **The script was not invoked end-to-end against a local checkout in this run**: the execution container could not resolve github.com, so a fresh checkout was unavailable. The bootstrap itself was executed in Python from the independently parsed canonical deltas. This is a reproduction of the resampling computation and input aggregation, but not a full clean-checkout replay of the repository script.

## Interpretation

This confirms the corrected medians and provides newly reproduced bootstrap intervals. It does not create new model evidence and does not test strict H1. Experiment 09 uses 32/64 target labels and fits a target-specific interaction head; it is few-shot donor composition/adaptation, not zero-target-information weight-only synthesis. The 12 groups share one synthetic donor population, so the 12 groups are not independent donor-bank replications.

Decision remains: no clear compiler advantage at 32 labels; a small within-bank advantage at 64 labels. Do not generalize to heterogeneous checkpoint populations, other tasks, or full model weight synthesis.

## Exact reproduction command

From the repository root:

```sh
python audits/pair_bootstrap_reproduction/clustered_audit.py experiments/09_donor_compiler/results.csv
```

Requirements: Python 3.10+ standard library only. Raw machine-readable output: `results.json`.
