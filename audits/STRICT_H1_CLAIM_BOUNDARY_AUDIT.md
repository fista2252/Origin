# Strict H1 claim-boundary and reproducibility audit

Date: 2026-12-16  
Base: main `6a5cb7d60c7142c099a1cedc4b66fbe724558ca9`  
Scope: independent protocol/claim audit; no new model scoring.

## Executive finding

The published 103k-donor result is internally consistent with a **few-shot donor-composition** claim, not the original strict H1 claim. The distinction is not semantic: the information boundary, inference procedure, and estimand differ.

The frozen Experiment 09 protocol gives the compiler 32 or 64 labeled target observations `(x,y)`, then selects donor networks and fits a multilinear interaction head. The target labels are used directly in support-only model selection and ridge fitting. The generated executable retains selected donor branches and fitted coefficients. This is a valid and potentially useful construction workflow, but it is not zero-update weight-only synthesis under the original proposal.

## Source records inspected

| Record | Ref / blob |
|---|---|
| Original H1/H2 proposal | main `docs/ORIGINAL_HYPOTHESES.md`, blob `69c6071232099a5cf4a751fba62b5fc4122e118c` |
| V1 acceptance criteria | main `docs/V1_CHECKLIST.md`, blob `b4c7c6c2afc0b5377a0c450afe7df42e4e07bc15` |
| Current research roadmap | main `docs/HANDOFF.md`, blob `e4e14f4b8c1c9c72ee85c6ff5fa1e90cd06dba1b` |
| Experiment 09 frozen protocol | main `experiments/09_donor_compiler/PROTOCOL.md`, blob `56731e3dbb1e065144091453ab1482907406bb40` |
| Experiment 09 results narrative | main `experiments/09_donor_compiler/README.md`, blob `c54d49fdbd80882d3d96da75c22015f592857264` |
| Experiment 09 implementation | main `experiments/09_donor_compiler/benchmark.py`, blob `a1f45ad59048a3b823c94d56b76b2e4c0479b46f` |
| Dated evidence ledger | main `docs/PROGRESS.md`, blob `b99f8e44b468b5a2102da06d39fd39591cbbc922` |
| Research history | main `docs/JOURNEY.md`, blob `1ccd14fb2ac146319fb7ac4af8a576b886df1fe0` |
| Historical Codex handoff | `research/codex-handoff-45-46/CODEX_HANDOFF.md`, blob `65f92027dd08aa350373655057497a700e92ecd8` |

## Claim boundary

| Method family | Information available at target construction | What is fitted/changed | Classification |
|---|---|---|---|
| Original strict H1 | Architecture/task descriptor and source checkpoint population; no target examples, target checkpoint, or target-guided search | Generator emits a complete target state; no target update | **Weight-only synthesis** |
| Experiment 09 donor compiler | 32/64 target `(x,y)` observations plus donor bank | Support-driven donor selection and fitted interaction coefficients | **Few-shot donor composition / adaptation** |
| Experiments 45–46 | Analytic source-function/kernel representation | Selects/constructs a compact function approximant | **Analytic function approximation / pruning** |
| Distillation controls | Teacher outputs or labels used to train a student | Student weights optimized to reproduce teacher behavior | **Distillation** |
| Checkpoint initialization/transport | Target-family checkpoint or aligned target anchors | Target model is continued/edited/optimized | **Initialization or adaptation**, not strict synthesis |

Experiment 09's target labels are explicit in `PROTOCOL.md`: the compiler receives `x` and `y` from 32 or 64 support observations. `benchmark.py` passes support responses to `solve(...)`, fits candidates, and exports the selected donor composition. Its success therefore cannot be pooled into the strict H1 evidence ledger.

## What Experiment 09 does establish

The published record reports:
- 96/96 pair and triple draws below 0.05 NMSE for the trained relevant donor bank.
- 0/96 below that threshold for the matched random and unrelated trained banks.
- Saturating-link stress: 5/32 below 0.05.
- One source population/bank and one synthetic eight-dimensional regression domain.
- Two task seeds per target group; support budgets are nested.
- The V1 checklist still marks breadth and lifecycle cost open.

These are reported measurements from the pinned source record, not newly reproduced in this audit. They support usefulness of relevant trained donor functions under target support labels. They do not establish cross-bank generalization, three independent task families, or strict H1.

## H1/H2 status

**H1: unsupported; not disproven.** The original hypothesis asks whether heterogeneous source weights improve strict zero-update target performance over a homogeneous source zoo at equal target exposure and compute. The inspected main result does not instantiate that contrast under the required information boundary.

**H2: open.** A strict generated model must beat retrieval, aligned interpolation, and statistical-generation baselines on held-out task conditions. The current donor compiler uses target labels and is not an H2 strict synthesis result.

**V1: open.** The main checklist itself marks breadth and lifecycle gates open. The one synthetic domain must not be counted as three genuinely different families.

## New discriminating experiment to run next

Do not extend the donor compiler again for the purpose of claiming H1. The next confirmatory experiment should instantiate the original H1 protocol literally:

1. **Dataset and lineage:** use only licensed/public checkpoint files. Verify archive checksum, architecture, training dataset, parent/seed lineage and training stage. Unknown lineage is excluded from the confirmatory split.
2. **Eligibility:** require at least five independent source lineages and three held-out target lineages. Split by lineage before any normalization, alignment, generator fitting or model selection. Epoch snapshots from one run remain one lineage.
3. **Target exposure:** define a target-family anchor set and expose exactly the same anchor checkpoints to homogeneous and heterogeneous conditions. Additional source checkpoints and training compute are matched and separately accounted for.
4. **Methods:** homogeneous generator; heterogeneous generator; nearest checkpoint retrieval; symmetry-aligned interpolation; PCA/Gaussian or ridge statistical generation. Include a trained target reference for the achievable ceiling, but never feed it to the strict generator.
5. **Strict inference:** generator receives only the frozen architecture and permitted task descriptor. No target examples, target checkpoint, target outputs, gradient steps, calibration, batch-normalization updates, or target-evaluation-driven search.
6. **Freeze:** publish protocol, code commit, source manifest/checksums, split IDs, seeds, compute budgets, normalization rules, metric and acceptance margin before test scoring.
7. **Decision:** evaluate complete executable weights on untouched target tests. Report per-lineage paired deltas and uncertainty at the lineage level. If heterogeneity does not improve the frozen primary metric against homogeneous and simple baselines, archive the negative result and move to a distinct mechanism rather than tune this same generator indefinitely.

No confirmatory scoring was performed in this audit because the CIFAR-10 checkpoint archive could not be downloaded in this runtime (DNS resolution failed). No lineage count or model performance is inferred.

## Runtime / reproducibility limitation

GitHub source files and branch metadata were accessible through the repository connector. A direct raw GitHub archive/data fetch from the execution container failed with `Temporary failure in name resolution`. Consequently, this cycle did not download the checkpoint ZIP, run TorchScript replay, execute the full 1,408-row CSV verifier, or train models. No numerical results are fabricated.

## Decision

Keep the donor compiler as a separate few-shot construction line. Keep pruning/function approximation and distillation as separate baselines. Return research effort to strict H1 only when lineage-verified public checkpoints are available. Main was not modified.
