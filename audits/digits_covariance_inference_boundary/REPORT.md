# Independent inference-boundary audit: Digits covariance pruning

Date: 2026-12-18

## Scope

This audit independently recalculates the paired seed-level comparison from the committed raw CSV on the parent branch `research/digits-covariance-architecture-transfer`. It does not rerun model training and does not add new model evidence.

Source raw file:
`audits/digits_covariance_arch_transfer/raw_rows.csv`

Source report:
`audits/digits_covariance_arch_transfer/REPORT.md`

## Recalculated primary comparison

Define paired delta as empirical-full NMSE minus isotropic-Gaussian NMSE for the same teacher seed and compression budget. Negative favors empirical-full.

| Budget | Seed deltas (8117, 8123, 8129) | Mean delta | Wins |
|---:|---|---:|---:|
| 12 | -0.0155972581120, -0.0129298233906, -0.0063899502448 | -0.0116390105825 | 3/3 |
| 24 | +0.0017875272608, -0.0043782712486, -0.0085222142809 | -0.0037043194229 | 2/3 |

Recalculated means:

| Budget | Isotropic | Empirical full | Relative NMSE reduction |
|---:|---:|---:|---:|
| 12 | 0.1209779061876 | 0.1093388956051 | 9.621% |
| 24 | 0.0310721855716 | 0.0273678661487 | 11.921% |

The published aggregate table is arithmetically consistent with the raw rows to its displayed precision.

## Inferential boundary

There are only three independently initialized teacher seeds in this confirmatory comparison. The 450 held-out examples are not 450 independent model-training replications; they are nested within each teacher. The two compression budgets are also repeated measurements on the same teachers.

Therefore:
- 3/3 and 2/3 are descriptive seed-win counts, not a strong population-level significance claim.
- A nominal paired t-test with n=3 would depend heavily on an untestable small-sample distribution assumption and is not promoted as confirmatory evidence here.
- The result supports a directional replication on this dataset and setup, not broad transfer across datasets, architectures, or training lineages.
- The earlier 96-neuron Digits run and this 48-neuron run share the Digits dataset family; they are not a second-dataset replication.

## Method classification

The empirical-full selector uses source training inputs and teacher activations; the retained network's readout is fit to teacher logits on those same source inputs. This is source-data-assisted functional pruning/readout distillation. It is not weight-only synthesis, strict H1, H2, or zero-target-data generation.

## Decision

Retain the pruning observation as modest supporting evidence. Do not divert the primary ORIGIN program from strict H1/H2. The next discriminating H1 action remains acquisition and provenance/license/lineage verification of an accessible public checkpoint corpus. Do not relabel pruning or readout fitting as H1.

## Reproduction

Run:

```bash
python verify_raw_rows.py ../digits-covariance-architecture-transfer/audits/digits_covariance_arch_transfer/raw_rows.csv
```

The verifier uses only Python's standard library and checks the paired deltas, mean NMSE values, and seed win counts stated above. It does not train models.
