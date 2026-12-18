# H1 pilot 27 — paired-row delta audit

Date: 2026-12-15. Independent secondary analysis of the already-committed raw CSV; no new training, scoring, or reproduction run was performed. This is an audit of paired comparisons, not an independent replication.

## Frozen comparison

Source: `research/queue-19-42` at `074e98dfc0dad5eabd8956322d122a112d109f88`, file `experiments/19_42_queue_triage/generator.csv` (blob SHA `c2359239eafcc9970ccc8ccc9cdb44037a46c3c6`). The primary contrast is the frozen 12-checkpoint homogeneous versus heterogeneous canonical-ridge methods in experiment 27. Pair key is (seed, family, target angle). Lower NMSE is better. No method selection or threshold was changed.

## Independent paired calculation

Parsed the CSV and joined the two methods by the exact pair key. Results:

| Quantity | Result |
|---|---:|
| Matched target episodes | 54 |
| Homogeneous mean NMSE | 0.6512617932 |
| Heterogeneous mean NMSE | 0.7322113960 |
| Paired mean (heterogeneous − homogeneous) | +0.0809496027 |
| Paired median difference | +0.1240195877 |
| Episodes where heterogeneous was worse | 37 / 54 |
| Episodes where heterogeneous was better | 17 / 54 |
| Ties | 0 |

Per-family paired mean differences (heterogeneous minus homogeneous):

| Family | Episodes | Mean difference | Heterogeneous worse |
|---|---:|---:|---:|
| sine | 18 | +0.1141173508 | 14 |
| softsign | 18 | +0.1053116893 | 13 |
| product | 18 | +0.0234197681 | 10 |

This confirms the previously reported aggregate from raw rows and adds paired win/loss counts. The 54 target episodes share three seeds and one synthetic task grammar; they are not 54 independent source-population replications. Do not use the row-level win count as a significance test.

## Decision

The specific pilot-27 heterogeneous mixture remains a negative result: its mean error is higher and it loses on 37 of 54 paired target episodes, with positive mean difference in all three families. Do not rerun this same synthetic mixture with cosmetic hyperparameter changes. This does not disprove the broad H1 claim for other source populations or architectures.

## What this audit does not establish

- No fresh model training, model export, or standalone replay.
- No independent dataset or source-lineage replication.
- No uncertainty interval clustered by independently sampled source population.
- No matched end-to-end compute/lifecycle comparison.
- It does not convert this synthetic grammar result into evidence about real cross-domain checkpoint populations.

## Next discriminating experiment

The highest-value H1 test remains a lineage-disjoint public checkpoint population with licenses/provenance, common target architecture, identical target-family checkpoint exposure, and matched generator training compute. Freeze target task and source-lineage splits before scoring. Compare homogeneous and heterogeneous generators against nearest-checkpoint retrieval, aligned interpolation, PCA/ridge, and target-trained reference. Keep the target generator at strict zero-update inference: no target examples, target anchors, gradient refinement, distillation, pruning, or BN recalibration. Report per-task functional metrics and paired intervals resampled at the source-population/lineage level. If legally accessible compatible public weights cannot be obtained, record that as a blocker rather than substituting another synthetic proxy.

## Provenance

- Raw source ref: `research/queue-19-42`
- Raw CSV blob SHA: `c2359239eafcc9970ccc8ccc9cdb44037a46c3c6`
- Analysis: exact CSV parsing and deterministic pair join; arithmetic means and sign counts only.
- Main SHA observed before audit: `6a5cb7d60c7142c099a1cedc4b66fbe724558ca9`.
