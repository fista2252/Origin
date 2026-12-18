# ORIGIN research handoff — current repository snapshot

**Snapshot:** 2026-12-16  
**Main baseline:** `6a5cb7d60c7142c099a1cedc4b66fbe724558ca9` (verified unchanged during this audit)  
**Purpose:** independent review and next-experiment routing. Branch reports are evidence to inspect, not authority. No merge is authorized.

## Required starting points

1. Read `docs/ORIGINAL_HYPOTHESES.md`, `docs/JOURNEY.md`, `docs/V1_CHECKLIST.md`, `docs/PROGRESS.md`, and `docs/HANDOFF.md` on main.
2. The historical review snapshot `research/codex-handoff-45-46` remains available. Its `CODEX_HANDOFF.md` was written 15 December and predates the main-branch donor-compiler publication and subsequent repository documentation updates. Do not treat it as current main state or overwrite its history.
3. Inspect relevant pinned branches and raw evidence before repeating a result. In particular: `research/queue-19-42`, `research/cross-architecture-43-44`, `research/circuit45-46-math-audit`, `research/h1-paired-delta-audit`, `research/h1-prior-art-modelzoo-audit`, and `research/cifar10-sample-readiness-audit`.
4. Main's newest research evidence is the 103k-donor compiler study at `experiments/09_donor_compiler/`, plus the portable generator, transfer, and export audits. Its protocol and results were not present in the older 45–46 handoff snapshot.

## Current evidence ledger

| Area | Current decision | Correct interpretation |
|---|---|---|
| Original strict H1 | Unsupported; open | No confirmed heterogeneous-population gain in strict zero-update target-weight synthesis |
| Original H2 | Open / baseline-constrained | Must beat retrieval, aligned interpolation, PCA/ridge and strong generation baselines on held-out tasks |
| Experiments 27 and paired audit | Negative for tested synthetic mixture method | Heterogeneous mixture performed worse; does not disprove H1 generally |
| Experiments 43–44 | Gates failed | Adaptation/stitching and output alignment, not strict weight-only synthesis |
| Experiments 45–46 | CNN quality gate failed | Analytic function approximation / pruning, not new model synthesis |
| Covariance pilot | Generalization gate failed | Functional compression; do not relabel as H1 |
| Donor compiler, main commit 6a5cb7d | Strong narrow positive; V1 open | 32/64 target labels select and compose pretrained donors and fit a head; this is few-shot adaptation/composition |
| Donor compiler stress links | Failed | 5/32 trials below NMSE 0.05 across both support budgets |
| V1 lifecycle | Open | New audit finds nominal 2.72–3.19× vs poor-quality support MLP at 10k targets; not matched quality and not a 10× pass |
| Public CIFAR checkpoint archive | Not lineage-verified in prior audit | Need checksum, archive inventory, licenses, parent/run lineage and independent split before scoring |

### Donor compiler audit added 16 December

- Frozen protocol: `experiments/09_donor_compiler/PROTOCOL.md`, blob `56731e3dbb1e065144091453ab1482907406bb40`.
- Raw CSV: `experiments/09_donor_compiler/results.csv`, blob `fe6b45bf3b56f819ba167a3fce6d0dc04f94157d`.
- Summary: `experiments/09_donor_compiler/summary.json`, blob `c54d49fdbd80882d3d96da75c22015f592857264`.
- Frozen design implies 128 episode-budget units × 11 methods = 1,408 method rows.
- The nominal 10,000-target cost arithmetic is 17.996 ms ORIGIN total vs 57.428 ms support-MLP total (3.19×) at 32 labels, and 21.034 ms vs 57.140 ms (2.72×) at 64 labels. The support MLP is not quality matched; this cannot pass V1.
- Reproduction script: `audits/v1_lifecycle_cost_audit.py`. This is arithmetic and structural auditing of published summary values, not a fresh benchmark replay.

## Method taxonomy — mandatory

- **Strict weight-only synthesis:** complete target weights generated without target examples, target anchors, target-specific gradient updates, calibration or distillation.
- **Initialization/adaptation:** target weights or target labels are used to fit/refine a model; report separately.
- **Pruning:** remove weights/units from an existing trained target model; not synthesis.
- **Distillation:** train a student from teacher outputs/labels; not weight-only synthesis.
- **Donor compiler:** few-shot source selection and target-specific head fitting; useful but outside H1/H2 strict track.

## Next discriminating experiment

Priority remains strict H1/H2. First resolve a real, licensed public checkpoint set:
1. Retrieve a small public model-zoo archive using an available, non-paid route.
2. Verify SHA-256/MD5 against the dataset publisher.
3. Inspect archive contents without executing serialized model code.
4. Recover dataset/model cards, parent checkpoint IDs, training run IDs, seed, architecture, dataset and license.
5. Group epoch snapshots and fine-tunes by lineage; never split snapshots from one run across train/test.
6. Require enough independent lineages and held-out target lineages before scoring; otherwise stop at readiness audit.
7. Freeze target exposure, source counts, compute, seeds, metrics, and exclusions before running.
8. Compare homogeneous vs heterogeneous generators with nearest retrieval, symmetry-aware/aligned interpolation, PCA/ridge, and independently trained target reference. No target data/anchors or refinement in strict scoring.

Do not spend another cycle on variants of the failed synthetic heterogeneous-mixture benchmark. Do not claim novelty for generic heterogeneous weight-space learning; prior art is close. A useful contribution must identify a stricter information boundary or reproducible functional advantage.

## Standing constraints

Main is immutable. Use a new `research/*` branch, no force push, no merge, no settings changes. Preserve negative evidence. Use public licensed data only, no secrets/private samples, no paid compute, no untrusted remote-code execution. CPU jobs must be bounded with memory headroom. If archive access or compute is blocked, record the exact blocker and do a distinct reproducibility or literature audit. Never fabricate results.
