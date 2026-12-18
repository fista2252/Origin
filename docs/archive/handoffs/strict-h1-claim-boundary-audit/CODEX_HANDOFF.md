# ORIGIN research handoff — strict H1 priority

Updated 16 December 2026. This is a research-only working handoff; the historical `research/codex-handoff-45-46/CODEX_HANDOFF.md` remains preserved unchanged. Main is immutable for this work. Do not merge without explicit user approval. Treat branch reports as evidence to verify, not ground truth.

## Current decision

The original H1 remains **unsupported, not disproven**. H1 asks whether heterogeneous source weight populations improve complete zero-update target synthesis over a homogeneous population at matched target exposure and compute. H2 additionally requires beating retrieval, aligned interpolation and statistical-generation baselines on held-out task conditions.

The December 15 103k-donor benchmark is useful, but it is **few-shot donor composition**: it receives 32/64 target `(x,y)` observations, selects donor networks, and fits an interaction head. Do not relabel it as strict H1, weight-only synthesis, pruning or distillation. Its single synthetic domain and one donor bank do not pass V1 breadth or independent-population requirements.

## Read first

1. `docs/ORIGINAL_HYPOTHESES.md`
2. `docs/JOURNEY.md`
3. `docs/V1_CHECKLIST.md`
4. `docs/HANDOFF.md` and `docs/PROGRESS.md`
5. `experiments/09_donor_compiler/PROTOCOL.md`, README, benchmark.py, raw CSV, summary and export manifest
6. Historical `research/codex-handoff-45-46/CODEX_HANDOFF.md`
7. `audits/STRICT_H1_CLAIM_BOUNDARY_AUDIT.md` on this branch

## Evidence / decision ledger

| Evidence | Classification | Decision |
|---|---|---|
| Original weight generators and H1 pilot | Strict weight-space generation; negative/weak versus retrieval in tested settings | Do not repeat naive flat diffusion/flow or indiscriminate heterogeneity |
| Experiments 11–18 and 27 | Solver, checkpoint transport, trajectory, and paired-delta studies; several target anchors/adaptation or restricted synthetic settings | Preserve as separate evidence; no universal synthesis claim |
| Experiments 43–44 | Paired bridge and data-free probe methods; gates failed | Archive failures; do not relabel stitching as synthesis |
| Experiments 45–46 | Gaussian-ReLU analytic approximation / neuron selection | Function approximation and pruning, not strict H1 |
| Covariance pilot | Functional compression pilot; failed generalization gate | Do not tune same covariance method indefinitely |
| Experiment 09 donor compiler | 96/96 pair/triple trials below 0.05 NMSE against matched random/unrelated controls; 5/32 saturating trials; target labels used | Few-shot donor composition only; V1 breadth/lifecycle open |
| Pair-vs-Bayesian audit | One donor bank; nested support budgets; target groups reused across task seeds | Conditional comparison only; independent bank replication absent |
| Bootstrap correction branches | Statistical discrepancies recorded; use canonical raw CSV and executable verifier before citing intervals | Do not quote unverified confidence intervals |
| CIFAR-10 sample readiness | Public sample identified, internal lineage/archive not verified | No confirmatory H1 split until archive and provenance are verified |

## Next discriminating experiment: strict H1 lineage-disjoint pilot

Proceed only when public licensed checkpoint bytes and lineage metadata are accessible.

- Verify checksum and inspect archive without executing untrusted code.
- Group epoch snapshots by training lineage. Do not split checkpoints from one run across train/test.
- Require at least five independent source lineages and three held-out target lineages.
- Expose identical target-family anchor counts to homogeneous and heterogeneous conditions; match auxiliary checkpoint counts, training steps, model capacity, seeds and compute.
- Compare homogeneous generator, heterogeneous generator, nearest checkpoint, symmetry-aligned interpolation, PCA/Gaussian or ridge generation, and trained target reference.
- Freeze source manifests, lineage split, architecture, normalization, seeds, budgets, metric, noninferiority margin and code commit before scoring.
- At synthesis, provide only architecture and permitted task descriptor. No target examples, target checkpoint, target outputs, gradient updates, calibration, BN recalibration or target-evaluation-guided search.
- Report per-target-lineage paired metrics, lineage-level uncertainty, full executable-state checks and cold/amortized cost.
- If heterogeneity fails the gate, archive the negative result and change hypothesis; do not endlessly tune the same generator.

## Runtime blocker / work completed

GitHub source and branch metadata were readable. Direct raw GitHub download from the execution container failed due DNS resolution, so no checkpoint archive, full raw CSV execution, TorchScript replay or new model training was possible in this cycle. The claim-boundary audit is committed in `audits/STRICT_H1_CLAIM_BOUNDARY_AUDIT.md`. No performance values were generated.

## Standing rules

Never modify, merge into, or force-push main. Never change repository settings. Never authorize paid compute or spending. Use public/licensed data only; do not reconstruct private samples or access secrets. Avoid executing untrusted model code. Bound CPU threads and memory. Preserve raw evidence, exact hashes, commands, seeds and failures. Keep weight-only synthesis, adaptation, pruning and distillation in separate result categories. Do not automatically approve a merge.
