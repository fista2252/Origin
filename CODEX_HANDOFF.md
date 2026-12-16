# ORIGIN — research handoff for independent Codex review

15 December 2026. Review snapshot, not an instruction to accept prior claims. Main is immutable for this work. Do not merge without explicit user approval. Treat all branch reports as hypotheses/evidence to verify, not authoritative ground truth. The user wants a new efficient method for constructing useful networks, not a succession of renamed existing techniques. H1 (heterogeneous weight populations improve strict zero-update synthesis at matched target exposure/compute) remains unsupported. H2/H4/H6 and the 10x lifecycle gate remain open. Negative pilots are evidence against tested implementations, not proofs of impossibility.

## Start here

1. Read main's docs/ORIGINAL_HYPOTHESES.md, docs/JOURNEY.md and docs/V1_CHECKLIST.md. Separate strict zero-anchor synthesis from adaptation, distillation, pruning and initialization.
2. Inspect branches at the pinned commits below; do not assume all are ancestors of each other. Compare protocols, raw rows, source, tests, freeze manifests and exports. Verify hashes and run focused reproduction; flag missing artifacts and confounds. Avoid merging all branches wholesale.
3. For each result classify mathematical identity, empirical result, unsupported generalization or untested question. Review literature before making novelty claims.
4. Spend expensive reasoning/compute only on experiments that can distinguish the remaining hypotheses from ordinary retrieval, distillation, pruning, kernel and fine-tuning controls. Stop a method when its predeclared gate fails; archive failures and move to the next distinct question.

## Branch map (observed heads)

| Branch | Commit | Evidence / decision |
|---|---|---|
| main | 6a5cb7d60c7142c099a1cedc4b66fbe724558ca9 | Original hypotheses, earlier experiments, frozen V1 gates |
| research/solver-independent-pilot | a6f3bd8ce98fbf6b7eb2cdc9d34299ff9398fcff | 11: learned donor composition works in a designed synthetic grammar; saturation 48/48; no unrestricted synthesis |
| research/fast-solver | 06728453b11a83e690d2c5c361fe3ac0f3206325 | 12: 5.07x head-only median fit speedup, 94/96 both methods; not lifecycle |
| research/checkpoint-transport | 742cfa1c4d2f16cfd4af4589c4e71325880e52bf | 13: homogeneous beats mixed; structured related transport helps; target anchors |
| research/learned-neuron-span | 2b1227a9074e5598353c9125d56d9a83d18f67a0 | 14: canonical neuron coverage fails vs unchanged anchor |
| research/checkpoint-tomography | 67e069a8f4212b2f6ef225419ef83639e6dea269 | 15: exact restricted ridge-head reconstruction with deliberately informative checkpoints; direct statistics cheaper |
| research/trajectory-lab | 1ec90d1dbb6fc6b890872e60dd2148711e700f80 | 16–18: ordinary trajectory inversion unreliable; forecast fails vs hold; active probes work for quadratic heads; initial preprocessing failure preserved |
| research/queue-19-42 | 074e98dfc0dad5eabd8956322d122a112d109f88 | 19/24 items tested (many reduced scope); pure generator loses, weight matching useful, RBF beats learned transfer; lifecycle gate failed; 34–36,40,42 blocked |
| research/cross-architecture-43-44 | 09a1c7060ccc0c6e1385076927034eb24368a2be | 43–44: paired bridge and data-free probes fail gates; affine ridge stitching = ridge logit distillation |

## What to deprioritize

Do not repeat naive flat checkpoint diffusion/flow, indiscriminate heterogeneous data, geometric neuron coverage, ordinary linear stitching or synthetic grammar tuning without a genuinely new falsifiable mechanism. Do not treat exact function copying, head refitting, retrieval, weight-space symmetry or output regrouping as new semantic capability. Experiments are small, with correlated episodes and reused datasets. Their negative results do not universally falsify H1. External pretrained adapter work remains unrun due to inaccessible weight files, not a negative result. Review blocked experiments rather than quietly relabeling proxies.

## Next highest-information tests (ordered, conditional)

A. Independent replay and audit: recreate 11/12, 27, 43/44, 45/46 from pinned sources, check evaluation isolation, matched data budgets, hidden confounds, actual model replays and precision. Recover missing ZIP evidence from the user if needed. If a key result fails, investigate reproducibility before extrapolating.

B. Weight-only functional metric rather than raw geometry: 45/46 use exact shallow Gaussian ReLU inner products. On fresh seeds test covariance-informed metrics with covariance estimated only from permitted source metadata/weights, compare exact same-width greedy kernel, random/magnitude pruning, conventional data-free distillation and real-calibration upper bounds. Freeze before scoring. Require improvement vs strong data-free baselines in at least two independently trained architectures and a second actual dataset. Measure all costs and compression vs the original compact CNN, not merely unrolled dense representation. Stop if only Gaussian-domain proxy improves. This is function approximation, not H1.

C. Information-bearing composition with learned primitives: test disjoint source functions and held-out descriptor-defined combinations not leaked to any source; compare direct algebraic composition, exact circuit union, distillation, kernel and scratch. Only investigate learned discovery of a shared representation if it beats direct composition at matched information. Use random/unrelated/shuffled controls and clearly separate supported composition from new semantics.

D. Real licensed pretrained cross-lineage adapters (34–36): when local weights are accessible, use small architectures and target-task/lineage splits. Compare established Task Arithmetic, TIES, LoraHub-style weighting, LoRA/fine-tuning, distillation and random controls. Record license/provenance. No paid jobs without separate permission. Do not infer capability from a proxy.

E. Strict H1/H2 decisive pilot: same target-family anchor checkpoint exposure across conditions, additional matched auxiliary counts/compute, train separate homogeneous and heterogeneous generators, include retrieval/aligned interpolation/PCA/ridge and trained target reference; no target anchors, target data or refinement at synthesis. Hold out task conditions AND source lineage. Report per-family paired results and weight/functional novelty. Stop or redesign if auxiliary weights offer no repeatable functional gain. Only then scale H4/H6 and lifecycle audit (40–42).

## Standing research rules

Every new experiment gets a separate research branch or isolated subdirectory on a research-only branch. Do not touch main, change repository settings, force-push or merge. Record exact commands, versions, seeds, local freeze hash, raw metrics and exclusions; separate exploratory revisions from confirmatory results. Include source creation, search, fit, serialization, validation, inference, storage and amortization for lifecycle claims. No fabricated tests, fake independent replication, inflated counts or scientific novelty claims. No paid compute, private sample reconstruction, secrets, or remote-code execution from untrusted models. Use bounded CPU jobs, leave memory headroom, avoid concurrent oversubscription and thermal risks. If compute or data access is blocked, document the specific blocker and switch to a distinct feasible task. Do not waste repeated runs on a failed gate. Do not automatically merge even positive results. User retains decision authority.


## New audit — 15 December 2026

- `research/h1-pilot27-audit`: independent static audit of experiment 27 raw CSV and frozen protocol. Parsed 756 method rows representing 54 target episodes, not 756 independent replications. Heterogeneous canonical mean NMSE 0.732211 vs homogeneous 0.651262; heterogeneous is worse in all three synthetic families. The result confirms the existing negative gate but is not an independent rerun and does not falsify broad H1. See `audits/H1_PILOT27_AUDIT.md`. Next discriminating test: a lineage-disjoint public checkpoint population with matched target exposure and strong retrieval/interpolation/PCA baselines; block rather than substitute synthetic data if licensed weights are unavailable.


## 16 December 2026 — paired H1 pilot-27 audit

- `research/h1-paired-delta-audit`: independent deterministic re-analysis of the 54 paired experiment-27 CSV episodes. Homogeneous mean NMSE 0.6512617932; heterogeneous 0.7322113960; paired mean delta +0.0809496027; heterogeneous worse on 37/54 episodes. All three synthetic families have positive mean delta. See `audits/H1_PILOT27_PAIRED_DELTA_AUDIT.md`.
- This is a secondary calculation on existing raw rows, **not** fresh training or independent replication. Rows share three seeds and one synthetic grammar. It strengthens the specific negative decision for this protocol but does not falsify broad H1.
- Latest observed research heads at this review: `research/h1-pilot27-audit` b51e7ebbcd4a4436f87d5b412130005e8c2130d7; `research/weight-covariance-pilot` 89d676a3e6c17d511ae560a96b09a43197a4e1cb; this paired audit branch is now current. The handoff snapshot on the original `research/codex-handoff-45-46` remains historical; use this branch's handoff for the newer audit ledger.
- Next decision remains a lineage-disjoint, public, licensed checkpoint population with matched target-family exposure and compute, strict zero-update synthesis, and retrieval/aligned-interpolation/PCA-ridge controls. No compatible public checkpoint population was downloaded or evaluated in this run; availability/provenance is a prerequisite. Do not substitute another synthetic grammar and call it cross-domain evidence.


## New readiness audit — 15 December 2026

`research/h1-public-lineage-readiness` adds `audits/H1_PUBLIC_LINEAGE_READINESS.md`. Literature review reinforces that weight-generation evaluations must test nearest-checkpoint memorization and strong simple baselines (Zeng et al., CVPR 2026). MergeBench distinguishes common-base task-vector merging methods (Task Arithmetic, TIES, DARE, etc.) from strict weight-only synthesis; calibration/output-space projection is adaptation, not the strict track. No new model training or scoring was done in this cycle because a compatible, provenance- and license-verified public checkpoint corpus with lineage metadata and accessible weight files was not established. This is a blocker, not a negative result. Next action: build a candidate checkpoint manifest (model ID, license, base lineage, architecture/tensor schema, download size/accessibility) before any H1 generator training. Freeze lineage-disjoint splits, matched source counts/compute, nearest retrieval, valid aligned interpolation/model soup, PCA/ridge and target-trained reference controls before scoring. Use Task Arithmetic/TIES/DARE only for common-base fine-tune merging, explicitly separate from synthesis. See `audits/H1_PUBLIC_LINEAGE_READINESS.md` for citations, gates and taxonomy.


## 2026-12-15 scheduled audit: active task specification

- Branch: `research/active-task-specification` at `78268f0cfcd32de99240343648610bcf0064883`.
- New audit branch: `research/active-spec-repro-audit`.
- Audit: `audits/ACTIVE_TASK_SPEC_STRUCTURAL_AUDIT.md`.
- Independent finite-domain checks: reconstructed 112 distinct candidate functions over all 256 Boolean inputs; exhaustively checked 560 ordered disjoint-triple XOR constructions and confirmed none belongs to the candidate library.
- Source-level caveat: Bayesian updates apply a 2% minimum noise likelihood even in the nominal 0%-noise condition (`max(0.02, flip)`). This is smoothing and should be explicit in future protocol revisions.
- Scope: no full 4,608-row rerun, no new training, and no independent accuracy replication. This active-query experiment uses target answers and is outside strict H1/H2 zero-target-information weight synthesis.
- H1 status unchanged: pilot-27 synthetic heterogeneous mix remains negative; broad H1 remains unsupported, not disproven. Real licensed lineage-disjoint checkpoint population remains the blocking prerequisite.
- Next H1 action: build a public checkpoint candidate manifest with model ID, architecture/schema, license, base lineage, tensor size, download availability and provenance before any training. Keep strict synthesis distinct from common-base model merging, adaptation, pruning and distillation.
- Integrity: main observed as `6a5cb7d60c7142c099a1cedc4b66fbe724558ca9`; no main write or merge.


## 16 December 2026 — handoff integrity and evidence-ledger refresh

This branch refreshes the review ledger only; it does not claim a new model result.

### Additional research heads observed
- `research/active-spec-repro-audit`: `7c19b2cd44f509746b77e110ab6158ecc3618d0a`; finite Boolean-domain structural audit, not full 4,608-row rerun.
- `research/h1-pilot27-audit`: `b51e7ebbcd4a4436f87d5b412130005e8c2130d7`; static raw-row audit.
- `research/h1-paired-delta-audit`: `15f6c696e7eb27c7af1bf4d6562d6ea1e7b30afa`; paired re-analysis, not fresh training.
- `research/h1-public-lineage-readiness`: `55a218dad4f14aee8c01e2fa0b3c2ce244df3dfb`; checkpoint-data readiness blocker.
- `research/weight-covariance-pilot`: `89d676a3e6c17d511ae560a96b09a43197a4e1cb`; function-approximation pilot, failed generalization gate.
- `research/codex-handoff-45-46`: `5cfcec27958cac4e5776be870a4addf64e279507`; historical handoff snapshot.
- `main`: `6a5cb7d60c7142c099a1cedc4b66fbe724558ca9`; unchanged.

### Evidence classifications and decisions
1. **Strict H1 remains unsupported, not falsified.** Pilot 27: homogeneous mean NMSE 0.6512617932, heterogeneous 0.7322113960, paired delta +0.0809496027, hetero worse 37/54 episodes. These are correlated episodes over three seeds and one grammar, not 54 independent populations.
2. **45/46 and covariance pilot are function approximation/compression**, not H1. Exact function conversion and weight-only compression do not demonstrate generation of a new task function. Covariance pilot failed its cross-configuration gate.
3. **Active task specification is target-feedback task identification**, not strict weight-only synthesis. Its audit checked a 112 × 256 prediction matrix and 560 disjoint-triple XOR cases, but did not rerun all 4,608 scored rows. Its nominal 0%-noise update retains a 2% likelihood floor.
4. Keep adaptation, pruning, distillation, initialization and strict synthesis separate. Target support labels, anchors, optimizer updates or calibration disqualify a result from strict zero-target-information synthesis.

### Review finding: prior handoff was stale
The historical branch map omitted subsequently published audits and pilots. This supplement records their observed heads and distinguishes re-analysis from fresh runs; it does not overwrite historical evidence.

### Next discriminating experiment
Do not spend another synthetic mixture run. Assemble a provenance- and license-audited public checkpoint corpus with at least two independent source lineages per eligible architecture/task family. Freeze a lineage-held-out target split and target-family exposure budget. Compare homogeneous and heterogeneous generators against nearest-checkpoint retrieval, aligned interpolation, PCA/ridge, and a trained target reference. No target anchors/examples/updates at synthesis. If compatible public weights and provenance cannot be assembled using free resources, report that concrete blocker rather than substituting synthetic checkpoints.

### Resource/integrity statement
No new training or scoring was performed in this ledger-refresh cycle. No paid compute, external spending, private samples, or secrets were used. No writes to main, merges, force-pushes, or repository-setting changes were made.


## 16 December 2026 — donor-bank generator lineage audit

- New branch: `research/donor-bank-generator-lineage-audit`; audit: `audits/donor_bank_generator_lineage_audit/README.md`.
- Static inspection of main's Experiment 09 source found that each 12-donor bank is generated from one procedural truth-generator seed (relevant 1103; unrelated 2203). The twelve donor functions share one joint random directions/coefficient draw, one 24,576-row input matrix, and one minibatch stream. Donor networks are separately parameterized/optimized, but the bank is one generator-level population draw, not twelve independent task-family replications.
- Therefore 96/96 in-grammar episode successes are evidence within one procedural bank and grammar, not evidence of cross-bank robustness. Task seeds 40109/40111 do not create new donor populations. Prior leave-one-group-out task analysis does not solve this bank-level dependence.
- No training or target scoring was performed. A static audit script and two tests were added; tests were not executed in this remote-only environment.
- Next experiment: at least five independently generated donor-bank populations, held out at bank level, with identical architecture/compute and frozen retrieval, kernel, RBF, random, unrelated, and support-only controls. Compute uncertainty over banks, not episodes. This is still support-labelled adaptation/assembly, not strict H1.
- Main was not written. This branch is based directly on main commit `6a5cb7d60c7142c099a1cedc4b66fbe724558ca9`; verify branch and main refs after commit.


## 16 December 2026 — Experiments 45–46 evidence completeness audit

- Branch: `research/45-46-evidence-completeness-audit`.
- Static source/protocol review of `research/codex-handoff-45-46/experiments/45_46_circuit_analysis`. CNN receptive-field unrolling and pooling-to-readout mapping are source-level consistent with the stated architecture; exact ReLU Gaussian Gram is appropriate for isotropic Gaussian inputs, not necessarily the digits distribution.
- Evidence packaging blocker: source branch contains protocol, code, focused tests, replay script and freeze manifest, but not the claimed 4 per-seed CSVs, checks JSONs, two exports and two probe bundles. REPRODUCE.md says these reside in a companion ZIP supplied in chat. This run could not independently verify its hashes, execute tests, replay models or recompute the 144-row summary; no such execution is claimed.
- Protocol gate does not require beating random-refit, empirical-input greedy kernel, or data-free distillation. Real-calibration uses 256 unlabeled training images and is privileged adaptation; it is not the weight-only arm. Existing report correctly records the CNN quality-retention gate failure and does not claim CNN compression.
- Added `audits/45_46_evidence_completeness_audit/` with a packaging/hash checker, minimal tests, and decision report. This audit is not a new benchmark score and does not alter the prior negative result.
- Next: recover/publish the companion evidence bundle with checksums before numerical reproduction. For a new pruning/function-approximation study, use a different real dataset and include empirical-kernel and data-free-distillation baselines. Strict H1 remains blocked on a licensed, accessible, lineage-disjoint public checkpoint corpus; do not relabel pruning/adaptation as synthesis.
