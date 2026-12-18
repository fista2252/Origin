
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


## 17 December 2026 — independent Experiments 45–46 micro-reproduction

Branch: `research/45-46-independent-repro-audit`. See `audits/EXPERIMENTS_45_46_INDEPENDENT_REPRO_AUDIT_2026-12-17.md`.

- Inspected the frozen 45–46 protocol, README, reproduction instructions, source, tests, and freeze manifest.
- Independently mirrored the three focused circuit tests on CPU: Gaussian ReLU Gram closed-form entries PASS (4/4 at 1e-12); CNN-to-dense compilation PASS (allclose at 1e-12); redundant-subset residual PASS (0.0, threshold <1e-8).
- Environment: Python 3.13.5, NumPy 2.3.5, SciPy 1.17.0, PyTorch 2.10.0+cpu. This is a mathematical micro-reproduction, not direct execution of the repository test runner.
- Full 144-row/four-seed benchmark reproduction remains BLOCKED: the branch contains the nine source/protocol files but no raw per-seed CSVs, check JSONs, NPZ exports or companion ZIP. The README says those artifacts are in a chat-supplied `ORIGIN_Circuit_45_46.zip`; that archive was not available in this run. Freeze SHA-256 entries were inspected but not independently verified.
- Preserve the prior overall gate failure: the README reports MLP analytic width-32 balanced accuracy 96.30% vs teacher 96.77%, but CNN 84.01% vs teacher 95.97%, below the frozen 95% retention requirement. No aggregate pass.
- Method classification: teacher-dependent compression / analytic readout refit, not strict H1/H2. No heterogeneous checkpoint-population generator, no target-zero-update generation, and no H1 score.
- Independent methodological audit: isotropic Gaussian ReLU Gram is exact for its assumed Gaussian input law, not automatically for the digit distribution; CNN unrolling destroys parameter sharing and the reported 2,378-scalar 32-unit dense model is larger than the original 1,024-parameter CNN; analytic Gram cost is excluded from reported fit timing.
- Next action: recover and verify the companion ZIP before claiming full reproduction. Then, only as a separate non-H1 function-compression study, test a source-only covariance-informed functional metric on a second public dataset against Gaussian, random, magnitude, data-free distillation and structure-preserving CNN filter pruning. Keep any real-target calibration arm explicitly privileged/adaptation.
- No new benchmark training or scoring; no paid compute, private data, external spending, or main-branch changes.



## 18 December 2026 — public CIFAR model-zoo corpus discovery

Branch: `research/public-cifar-modelzoo-corpus-discovery`. Report: `audits/public_cifar_modelzoo_corpus_discovery/REPORT.md`.

A material update to the H1 corpus blocker: Hugging Face metadata identifies two licensed, weight-bearing CIFAR-10 model-zoo datasets:
- `weightspacelabs/eval-zoo-resnet18-cifar10`: 10 ResNet-18 training trajectories (seeds 1–10), epochs 0–50, 510 FP32 checkpoints, 122 tensors/checkpoint, CC BY 4.0.
- `weightspacelabs/eval-zoo-vit-cifar10`: 10 ViT-Small trajectories, epochs 0–100, 1,010 FP32 checkpoints, 21.3M parameters/checkpoint, approximately 86 GB total, MIT license.

These are concrete candidate sources for a bounded architecture-heterogeneous weight-space pilot. They share CIFAR-10 and task domain; seed runs are not independent research-group/data lineages. This is not cross-modality evidence and does not itself establish H1. The full ViT archive must not be downloaded; consider final-epoch-only files after confirming exact file sizes and hashes.

No checkpoint bytes were downloaded, no weights loaded, and no scoring/training was done. License tags, counts and descriptions were inspected through Hugging Face repository metadata; file-level hashes, upstream dependency licensing, and seed-level provenance remain to verify.

**Next discriminating action:** perform a ResNet-18 repository file-manifest preflight, select one final checkpoint per seed, verify checksums and safe loading into a pinned implementation, and produce a provenance manifest. If that passes, add a small final-checkpoint-only ViT subset. Then freeze a held-out-seed protocol comparing ResNet-only versus ResNet+ViT auxiliary populations with matched exposure/compute and retrieval, weight-matching/interpolation, PCA/statistical and random controls. No target labels, target examples, anchors, target checkpoint, gradient updates or calibration in strict H1 inference. Any distillation or target-data fit is a separately labelled adaptation track.

This narrows (but does not close) the prior corpus blocker. Main remains immutable at `6a5cb7d60c7142c099a1cedc4b66fbe724558ca9`.
