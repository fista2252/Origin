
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


## 17 December 2026 — bounded CPU pruning result

New branch `research/breast-cancer-distribution-aware-pruning` adds a small public scikit-learn Breast Cancer Wisconsin experiment. This is deliberately classified as pruning / functional approximation, not H1/H2. Three 30→64→2 bias-free-hidden ReLU teachers were trained on one fixed stratified split (seed 6201; teacher initialization seeds 6101, 6107, 6113). At 16 hidden units, empirical unlabeled calibration reduced mean held-out teacher-logit NMSE from 0.002039 (analytic isotropic Gaussian Gram) to 0.001447; at 32 units it was slightly worse, 0.000371 vs 0.000349. Mean teacher balanced accuracy was 0.949547. Magnitude mask was much worse in logit fidelity; magnitude plus analytic readout refit recovered much of it. Only three initialization seeds and one dataset split were used; no significance claim. The empirical arm uses 128 unlabeled target-domain training inputs and teacher logits, so it is privileged real-calibration/data-free distillation plus pruning. The analytic arm is weight-derived functional pruning. No complete checkpoint generation, no target-free synthesis, no H1 evidence.

Reproducible script, focused tests, protocol, aggregate results and report are under `audits/breast_cancer_distribution_pruning/`. The run was executed in a bounded local CPU analysis runtime (one thread). The committed standalone script/tests have not yet been replayed from a clean checkout. Protocol choices were fixed before scoring in the run plan, but no pre-run commit hash was created; preserve that limitation.

Next: do not expand this into another branch series. If pruning remains useful, require a second genuinely different dataset split and architecture with matched calibration budget; otherwise return priority to the strict H1 corpus gate and the 45–46 cross-dataset functional-metric direction. H1 remains unsupported; H2 remains open.


## 17 December 2026 — digits source-covariance pruning result

Branch: research/digits-source-covariance-pruning. A bounded CPU experiment trained five 64→96→10 ReLU MLP teachers on scikit-learn digits (1,347 train / 450 held-out; stratified split seed 7319; teacher seeds 731,733,739,743,751; 180 full-batch Adam updates; one thread). Compared exact isotropic-Gaussian ReLU Gram against empirical activation Gram estimated from all unlabeled source training inputs and a deterministic 128-row source subset. At 24 units mean held-out teacher-logit NMSE was 0.072250 isotropic, 0.036483 full-source empirical, 0.054924 128-source; accuracy 0.953778, 0.957333, 0.952444 respectively. At 48 units NMSE was 0.019395, 0.008841, 0.017324; accuracy 0.965333, 0.972889, 0.966667. Full-source empirical improved NMSE on all five seeds at both widths (49.5% and 54.4% mean reductions vs isotropic). Five seeds/one split/one architecture: exploratory only, no significance claim. This is source-data-assisted pruning/readout reconstruction of already-trained teachers, NOT strict H1/H2 synthesis. Code, protocol, report and 30 raw rows are in audits/digits_source_covariance_pruning/. Run was executed in a separate Python 3.13.5 / PyTorch 2.10 CPU / NumPy 2.3.5 / sklearn 1.8 environment with one thread; committed script is not yet clean-checkout replayed. Protocol committed after execution; no cryptographic preregistration. Next: independent split + second architecture with matched source-input budgets and random/magnitude controls, or return to H1 corpus acquisition. H1 remains unsupported.
