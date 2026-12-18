# V1 donor-compiler ledger and lifecycle audit

**Audit date:** 2026-12-16  
**Audited source commit:** `6a5cb7d60c7142c099a1cedc4b66fbe724558ca9` (main)  
**Frozen protocol:** `experiments/09_donor_compiler/PROTOCOL.md`  
**Protocol blob:** `56731e3dbb1e065144091453ab1482907406bb40`  
**Raw rows blob:** `fe6b45bf3b56f819ba167a3fce6d0dc04f94157d`  
**Summary blob:** `c54d49fdbd80882d3d96da75c22015f592857264`

## Scope and freeze

This is a bounded, read-only reproducibility and lifecycle arithmetic audit. No benchmark values, source models, splits, or scoring rules were changed. The calculations below were fixed from the published summary schema before computing ratios:

- Count the six non-aggregate cells: pair/triple/link × 32/64 support.
- Each cell must contain 24 pair episodes, 24 triple episodes, or 16 link episodes per method.
- Each cell must contain the same 11 methods.
- The expected raw row count is the sum of episode-method rows across those cells.
- For the nominal 10,000-target workload, compare (a) source-cost-amortized ORIGIN build plus ORIGIN CPU query time with (b) support-MLP fit plus support-MLP CPU query time. Do not call this a matched-quality lifecycle gate unless the baseline's quality is competitive and all costs/hardware are aligned.

The audit script reads the checked-in `summary.json`; it does not train, download data, access private samples, or score a test set.

## Recomputed design accounting

The frozen design specifies:
- Pair: 12 held-out groups × 2 task seeds = 24 episodes per support size.
- Triple: 12 held-out groups × 2 task seeds = 24 episodes per support size.
- Saturating-link stress: 8 separate held-out groups × 2 task seeds = 16 episodes per support size.
- Two support budgets: 32 and 64 labels.
- Eleven methods per episode.

Thus there are `(24 + 24 + 16) × 2 = 128` episode-budget units and `128 × 11 = 1,408` method rows. This is protocol arithmetic checked against the published summary cell structure; it is not an independent re-run of the raw CSV parser.

## Lifecycle diagnostic

Using the 10,000-target amortized build values already recorded in `summary.json`:

| Aggregate cell | ORIGIN amortized build (ms) | ORIGIN query (ms) | ORIGIN total (ms) | Support-MLP fit + query (ms) | Nominal ratio |
|---|---:|---:|---:|---:|---:|
| Main, 32 labels | 9.6279 | 8.3684 | 17.9963 | 57.4277 | 3.19× |
| Main, 64 labels | 12.7735 | 8.2610 | 21.0345 | 57.1397 | 2.72× |

Formula:
`ORIGIN_total = conservative_amortized_build_ms["10000"] + median_cpu_query_ms`

`Support_MLP_total = median_fit_ms + median_cpu_query_ms`

These are arithmetic diagnostics, not evidence that the V1 lifecycle gate passes. The support MLP has poor task quality in this benchmark (its mean NMSE is about 1.15 at 32 labels and 0.96 at 64 labels in the aggregate cells), so it is not a matched-quality comparator. Conversely, the summary does not establish a 10× advantage against a strong, quality-matched alternative. The current data therefore supports neither a 10× claim nor a definitive lifecycle rejection.

## Scientific classification

The donor compiler is **few-shot adaptation / donor selection and composition**:
- It receives 32 or 64 target input-label pairs.
- It selects among already trained donor networks.
- It fits target-specific interaction coefficients.
- The exported network retains the selected donor branches.

It is not strict H1/H2 zero-update weight-only synthesis. It is also not pruning (no source subnet is selected by removing redundant weights from one target model) and not distillation (no teacher-output transfer objective is used to train a student). Its positive result is useful evidence that a relevant donor bank can support a narrow, explicitly specified synthetic composition grammar.

The strict H1 question remains open: whether heterogeneous source checkpoint populations improve complete target-weight synthesis at matched target exposure/compute, without target anchors, target examples, or refinement.

## Findings and limits

1. The published summary's episode counts and the frozen protocol's group/seed design imply exactly 1,408 method rows.
2. The 10,000-target arithmetic yields nominal 2.72–3.19× ratios against the included support MLP, not 10×. Because that MLP is not quality-matched, these ratios are diagnostics only.
3. Pair/triple compiler results are strong within the designed synthetic grammar; the saturating-link gate remains failed (5/32 below NMSE 0.05 across the two support budgets, per the experiment report).
4. The independent Opus Bayesian comparator is competitive on pair tasks: the published summary reports 24/24 pair episodes below 0.05 at both support sizes. This further cautions against claiming a unique construction advantage from the compiler.
5. This audit did not fetch the model ZIP, rerun TorchScript replay, rerun source fitting, or independently reproduce the benchmark. GitHub cloning was blocked in this runtime by DNS resolution failure. No new accuracy measurement is claimed.

## Decision

- Keep the donor compiler as a successful **narrow few-shot donor-composition result**, not as H1 evidence.
- Keep V1's 10× lifecycle gate open.
- Do not scale the synthetic donor bank based on these results.
- Next discriminating experiment: a preregistered, lineage-disjoint public-checkpoint H1 pilot with a manifest/checksum audit first; compare homogeneous and heterogeneous generators against nearest-checkpoint, aligned interpolation, PCA/ridge, and a trained target reference under strict zero-update inference. If no suitable public checkpoint collection can be materialized and licensed, document the blocker rather than substitute the donor compiler.

## Reproduction

From the repository root:

```sh
python audits/v1_lifecycle_cost_audit.py
```

Expected key outputs are 1,408 rows implied by the summary schema, and nominal ratios of approximately 3.1911× and 2.7165× for main-32 and main-64. The script fails closed if the summary structure or these recorded arithmetic results change.
