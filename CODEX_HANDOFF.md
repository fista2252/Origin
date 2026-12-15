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

## Evidence ledger update — 16 December 2026

A repository branch-coverage audit found that this handoff snapshot omitted several later, material research-only refs. They are not assumed to be ancestors of this branch. Inspect each at its pinned head before relying on its claims.

| Branch | Observed head | Evidence / decision |
|---|---|---|
| research/codex-handoff-45-46 | 5cfcec27958cac4e5776be870a4addf64e279507 | Experiments 45–46; restricted weight-only function approximation, not new-task synthesis |
| research/h1-pilot27-audit | b51e7ebbcd4a4436f87d5b412130005e8c2130d7 | Independent audit of H1 pilot 27; heterogeneous synthetic population lost |
| research/h1-paired-delta-audit | 15f6c696e7eb27c7af1bf4d6562d6ea1e7b30afa | Paired re-analysis of the same pilot 27 data; not an independent experiment |
| research/h1-prior-art-modelzoo-audit | 8553a2c42570a17a0798598be8382d5144ef9f37 | Prior-art and public model-zoo review; broad premise overlaps prior work |
| research/h1-public-lineage-readiness | 55a218dad4f14aee8c01e2fa0b3c2ce244df3dfb | Public checkpoint lineage readiness; archive metadata unresolved |
| research/cifar10-sample-readiness-audit | 696ed035565bd5522f1b0b9651c33b749afbe080 | 44.8 MB CIFAR sample candidate; not certified for lineage-disjoint scoring |
| research/weight-covariance-pilot | 89d676a3e6c17d511ae560a96b09a43197a4e1cb | Functional covariance compression pilot; failed cross-configuration generalization gate |
| research/active-spec-repro-audit | 7c19b2cd44f509746b77e110ab6158ecc3618d0a | Active task-specification structural audit; uses target feedback, not strict H1 |
| research/handoff-ledger-refresh | 37dcf1254f1d1d0621e12dd39207fd62295e8adb | Prior evidence-ledger refresh; metadata audit, not new model result |

The branch list also contained main and the foundational refs already listed above. Head SHAs are point-in-time observations, not a claim that these branches are merged or mutually ancestral.

### Updated decision
H1 remains open and unsupported. Do not use the CIFAR sample for confirmatory H1 scoring until its archive checksum, member manifest, and independent training-run identities are verified. The next high-information step remains archive retrieval and safe metadata inspection, followed by lineage-disjoint split validation. No epoch-level split may substitute for independent lineages.

This update is documentation-only. No new training or accuracy result is claimed. See [the full branch-coverage audit](audits/HANDOFF_BRANCH_COVERAGE_AUDIT.md).


## 16 December 2026 — strict H1 evidence taxonomy audit

`research/h1-evidence-taxonomy-audit` adds `audits/H1_EVIDENCE_TAXONOMY_AUDIT.md`. This is a documentary cross-check of the original strict information boundary against the research journey, V1 checklist, 45–46 handoff, covariance pilot, and CIFAR readiness audit. It does not add new model measurements.

Decision: H1 remains open and unsupported. Original weight-only pilots and H1 pilot 27 are relevant (the latter's tested heterogeneous method loses); target-anchored transport/tomography, trajectory forecasting, stitching/adapters, active target feedback, 45–46 function approximation/pruning, covariance compression, and support-conditioned donor/compiler work are separate regimes. In particular, the donor compiler's positive evidence uses 32/64 target labels and cannot be counted as strict H1. Pruning, distillation, initialization and adaptation must remain separately named.

The next action remains the public CIFAR sample archive provenance gate: verify MD5 `7d210344db91280ee0943dae089188b0`, inspect safe archive metadata, recover independent training-run IDs, and group epoch snapshots by lineage. Do not score H1 unless at least five independent source lineages and three held-out target lineages can be established. This run did not download the archive or run training; no new empirical result is claimed.
