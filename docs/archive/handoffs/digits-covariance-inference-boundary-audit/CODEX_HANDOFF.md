
# ORIGIN — research handoff for independent Codex review

15 December 2026. Review snapshot, not an instruction to accept prior claims. Main is immutable for this work. Do not merge without explicit user approval. Treat all branch reports as hypotheses/evidence to verify, not authoritative ground truth. The user wants a new efficient method for constructing useful networks, not a succession of renamed existing techniques. H1 (heterogeneous weight populations improve strict zero-update synthesis at matched target exposure/compute) remains unsupported. H2/H4/H6 and the 10x lifecycle gate remain open. Negative pilots are evidence against tested implementations, not proofs of impossibility.

## Start here

1. Read main's docs/ORIGINAL_HYPOTHESES.md, docs/JOURNEY.md and docs/V1_CHECKLIST.md. Separate strict zero-anchor synthesis from adaptation, distillation, pruning and initialization.
2. Inspect branches at the pinned commits below; do not assume all are ancestors of each other. Compare protocols, raw rows, source, tests, freeze manifests and exports. Verify hashes and run focused reproduction; flag missing artifacts and confounds. Avoid merging all branches wholesale.
3. For each result classify mathematical identity, empirical result, unsupported generalization or untested question. Review literature before making novelty claims.
4. Spend expensive reasoning/compute only on experiments that can distinguish the remaining hypotheses from ordinary retrieval, distillation, pruning, kernel and fine-tuning controls. Stop a method when its predeclared gate fails; archive failures and move to the next distinct question.

## Branch map (historical snapshot)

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

## 16 December 2026 — canonical ledger refresh

The branch inventory has expanded substantially beyond this historical snapshot. Recheck live branch heads rather than treating this table as exhaustive. A separate canonical handoff now exists at `research/canonical-pair-audit-protocol/CODEX_HANDOFF.md`.

Important statistical correction: `research/pair-audit-median-correction` supersedes two erroneous median values in `research/donor-pair-clustered-audit`'s original protocol. Canonical medians are 32-label **−0.00010363487821026971** and 64-label **−0.00024553263340871406**. Mean paired deltas and wins remain +0.00011282315149736192 (7/12) and −0.00022431182971407838 (11/12). The earlier bootstrap intervals were **not** re-certified by the median correction; do not cite them as rerun. The canonical handoff's next action is to execute the median verifier and 50,000-resample group bootstrap against the exact CSV, preserving Python version, command, raw stdout and file hash. This is a reproducibility check, not new model evidence.

Additional observed branches include `research/active-task-specification` (commit 78268f0; 96-trial active task-specification summary), `research/active-spec-repro-audit` (commit 7c19b2c; structural audit/handoff), `research/canonical-pair-audit-protocol` (commit f739265), `research/h1-public-lineage-readiness` (55a218d), `research/strict-h1-corpus-gate-audit` (105a6d9), `research/five-bank-hierarchical-rng-audit` (f42d10a), and `research/covariance-pilot-seed-aggregation-audit` (c8d0257). These are not necessarily descendants of one another; inspect each pinned branch independently.

Strict H1 remains blocked on a provenance- and license-verified, lineage-documented public checkpoint corpus with accessible weight files. Synthetic donor composition, active task specification, pruning, distillation, and few-shot adaptation must not be relabeled as H1. The main V1 checklist still records breadth and lifecycle gates as open. No new training or H1 score was produced in this refresh.


## 17 December 2026 — bounded confirmatory pruning replication

Branch `research/digits-covariance-architecture-transfer` adds a precommitted second-architecture/split study at `audits/digits_covariance_arch_transfer/`. Protocol and runnable script were committed before confirmatory scoring (protocol commit 03a510f; script commit c0f9dc7). Dataset is public scikit-learn digits; split seed 20261217; hidden width 48; teacher seeds 8117/8123/8129; 150 full-batch Adam updates; one Torch thread; widths 12 and 24. Methods: exact isotropic Gaussian ReLU Gram, empirical full-source activation Gram, empirical 128-row Gram, random selection, magnitude selection. All selected subsets receive the same source-input teacher-logit ridge readout reconstruction; no test rows/labels used during selection or fit.

Result: empirical full-source NMSE means 0.109339 vs isotropic 0.120978 at 12 units (3/3 seed wins), and 0.027368 vs 0.031072 at 24 units (2/3 wins). Directional replication criterion passed. Empirical 128-row method did not beat isotropic on mean at either width. Random/magnitude controls were materially worse. See raw_rows.csv, results.json, REPORT.md. This is source-data-assisted pruning/readout distillation of trained teachers, not weight-only synthesis, adaptation, H1 or H2. Three seeds, one dataset, and one architecture/split perturbation do not establish broad generalization. A clean-checkout replay remains outstanding.

Decision: retain as a modest pruning technique; do not let it displace strict H1/H2. Next priority remains a license/provenance-verified checkpoint corpus and complete zero-target-information weight generation against retrieval, aligned interpolation, PCA/ridge, and conventional references. If a new pruning transfer study is run, it must add a genuinely different dataset/architecture and be justified by a concrete compression question. Main was not changed; this branch is research-only and unmerged.


## 18 December 2026 — independent inference-boundary audit of Digits covariance pruning

Branch `research/digits-covariance-inference-boundary-audit` independently recalculates the paired seed-level arithmetic from the raw CSV on parent branch `research/digits-covariance-architecture-transfer`. Source-data-assisted pruning result is arithmetically consistent: at 12 retained units, empirical-full vs isotropic means are 0.10933889560512579 vs 0.12097790618761196, paired mean delta -0.011639010582486162, wins 3/3; at 24 units, means are 0.02736786614865977 vs 0.0310721855715673, paired mean delta -0.0037043194229075317, wins 2/3. This is an arithmetic verification, not a model rerun.

Inferential limitation: n=3 independent teacher seeds is too small for a robust population claim. Held-out examples are nested within teachers, and two budgets reuse the same teachers. Treat win counts as descriptive. The two Digits studies do not constitute a second-dataset replication. The method uses source inputs and teacher-logit readout fitting; classify it as source-data-assisted pruning/readout distillation, not strict weight-only synthesis, H1, or H2.

Verifier: `audits/digits_covariance_inference_boundary/verify_raw_rows.py`; report: `audits/digits_covariance_inference_boundary/REPORT.md`. Run against the parent branch's raw_rows.csv using Python standard library. No model training or new H1 evidence was produced. Main remains untouched. Next primary action remains accessible, license/provenance/lineage-verified public checkpoint acquisition, followed by strict zero-target-information synthesis against retrieval, aligned interpolation and PCA/ridge baselines.
