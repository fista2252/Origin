# ORIGIN independent research handoff

**Updated:** 16 December 2026  
**Base:** main `6a5cb7d60c7142c099a1cedc4b66fbe724558ca9`  
**This branch:** `research/donor-compiler-row-audit`  
**Purpose:** independent continuation; evidence is provisional until independently reproduced. Do not merge without explicit user approval.

## Start here

1. Read `docs/ORIGINAL_HYPOTHESES.md`, `docs/JOURNEY.md`, `docs/V1_CHECKLIST.md`, `docs/HANDOFF.md`, and `experiments/09_donor_compiler/PROTOCOL.md`.
2. The older `research/codex-handoff-45-46` snapshot (commit `5cfcec27958cac4e5776be870a4addf64e279507`) was inspected. It remains useful for its branch map and standing rules, but it predates the main-branch 103k-donor compiler study and must not be treated as the latest project handoff.
3. Inspect branch heads from GitHub before relying on historical summaries. The repository's default main head remains `6a5cb7d60c7142c099a1cedc4b66fbe724558ca9`; research branches are independent heads, not necessarily ancestors of one another.
4. Preserve strict H1/H2 as distinct from few-shot composition, target adaptation, pruning, distillation, model stitching and initialization.

## Evidence / decision ledger

| Evidence | Status | Decision |
|---|---|---|
| Original H1: heterogeneous weight populations improve strict zero-update synthesis at matched target exposure/compute | Unsupported / open | No current result establishes H1. Require lineage- and task-disjoint source populations, no target anchors/examples/refinement, and matched compute. |
| H2: generated weights beat retrieval, aligned interpolation and statistical baselines on held-out conditions | Open | Strong baselines and functional novelty checks remain mandatory. |
| Checkpoint transport pilot | Negative for tested mixed population; target anchors involved | Do not generalize to all heterogeneous populations. |
| Experiment 27 paired synthetic audit | Heterogeneous variant worse in tested synthetic setting | Archive; do not repeat naive mixture variations without a new mechanism. |
| Experiments 43–44 | Bridge/data-free probes failed gates; affine ridge stitching reduces to ridge logit distillation | Not strict synthesis. |
| Experiments 45–46 | Analytic shallow Gaussian ReLU function approximation / pruning; CNN gate failed | Not H1; retain failure. |
| Main 103k donor compiler | Pair/triple compositions strong; saturating-link stress weak | Few-shot donor composition with 32/64 target labels and fitted head, not strict weight-only synthesis. |
| 16 Dec independent row audit | 1,408 CSV rows; counts and medians match summary | Arithmetic reproducibility supported; model replay and full training reproduction not performed. See `audits/DONOR_COMPILER_ROW_ACCOUNTING_AUDIT.md`. |

## 103k donor compiler audit details

The raw CSV contains 1,408 rows: 11 methods × 128 rows. For trained compiler, pair/triple each have 24 scored rows per support budget (12 groups × two task seeds), with all 24 below NMSE 0.05. Link has 16 rows per budget (8 groups × two seeds), with 2/16 and 3/16 below threshold. The 32- and 64-label budgets are nested; they reuse target groups, the same source bank, and nested support points. Do not describe these as independent replications. The audit script recalculates the counts and medians from the committed CSV and checks summary consistency.

No TorchScript replay was executed in this cycle: this run had GitHub file access but no local repository checkout or Python runtime with the binary model/probe artifacts. No training, target scoring, or accuracy improvement is claimed.

## Next discriminating experiment

Do **not** keep tuning the synthetic multilinear compiler to chase the failed saturation gate. The next high-information experiment should be an independent, public, licensed real-checkpoint pilot:

1. Obtain the small public CIFAR-10 CNN checkpoint archive from the Model Zoo dataset only if its license and exact bytes can be verified. Never execute archive code.
2. Verify checksum, archive manifest, architecture compatibility, tensor keys/shapes/dtypes, and provenance.
3. Group snapshots from the same run/seed/parent into one lineage. Require at least five independent source lineages and three held-out target lineages before confirmatory scoring; otherwise report readiness failure.
4. Freeze a lineage-disjoint split and source-only normalization before scoring.
5. Compare nearest-checkpoint retrieval, symmetry/alignment-aware interpolation where mathematically valid, PCA/ridge statistical synthesis, homogeneous and heterogeneous weight-space generators, and an independently trained target reference.
6. Strict H1 track receives architecture/task descriptor only at synthesis. No target checkpoint, target labels/examples, gradient updates, target-specific calibration, pruning, or distillation. Report those latter methods in separate tracks.
7. Pair conditions at identical target-family exposure, source count, training steps/compute, and evaluation budget. Report per-lineage results, functional metrics, weight-space novelty after symmetry handling, wall time, memory and artifact size.
8. Stop if lineages cannot be verified or if heterogeneous data offers no repeatable paired functional gain over homogeneous and retrieval/PCA baselines.

## Standing safety and research rules

- Use public benchmark data and compatible licenses only. No private sample reconstruction, secrets, or untrusted remote-code execution.
- Free compute only. No paid jobs, external spending, or unbounded background runs.
- Keep CPU threads bounded, leave memory headroom, and obey runtime limits.
- Freeze protocol, seeds, exclusions, baseline tuning, metrics and gates before scoring.
- Preserve raw rows, manifests, checksums, commands, versions and negative results.
- Do not modify main, force-push, merge, change repository settings, or auto-approve a merge.
- Distinguish exploratory analyses from independent replications. Never inflate sample counts by treating nested support budgets or repeated seeds over the same target group as independent lineages.
