# ORIGIN — research handoff for independent Codex review

16 December 2026. Review snapshot, not an instruction to accept prior claims. Main is immutable for this work. Do not merge without explicit user approval. Treat all branch reports as hypotheses/evidence to verify, not authoritative ground truth. The user wants a new efficient method for constructing useful networks, not a succession of renamed existing techniques. H1 (heterogeneous weight populations improve strict zero-update synthesis at matched target exposure/compute) remains unsupported. H2/H4/H6 and the 10x lifecycle gate remain open. Negative pilots are evidence against tested implementations, not proofs of impossibility.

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

## Evidence ledger update — 16 December 2026

- `research/circuit45-46-math-audit` @ ddd505eb824810085b7d8bc35a68f008d44400f4: independent mathematical spot-audit of the 45–46 analytic ReLU Gram and greedy selection core. Four closed-form Gram discrepancies were 0, 0, 1.9491e-17, 0; redundancy fixture selected [0,2] and had 0.0 float64 residual. Limited numerical spot check, not a full reproduction.
- Reconfirmed the 45–46 overall gate FAILED: CNN balanced accuracy 84.01% vs teacher 95.97%, below the chance-adjusted 95% retention criterion. MLP-only gains do not rescue the joint gate.
- Category: function approximation / analytic pruning-readout refit, not strict H1/H2 weight-only synthesis. CNN unrolling is exact representation conversion and expands stored scalar count relative to the original compact CNN.
- Companion ZIP with raw rows and exports was not present in the inspected branch tree; no four-seed training replay or export replay was performed.

## Next discriminating experiment

Do not repeat the isotropic-Gaussian digits pilot. If a second public dataset and weights can be acquired under the free CPU budget, test a non-isotropic, source-weight-only functional metric against identical-width random, magnitude pruning, data-free pruning and calibration/distillation controls. Keep calibration-based methods out of the strict weight-only track. This remains compression/function approximation, not H1. H1 still requires independent training lineages, held-out task conditions, full target weights, zero target anchors/examples/updates, and retrieval/PCA/ridge baselines.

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


## 16 December 2026 — H1 prior-art and dataset correction

See [audits/H1_PRIOR_ART_MODELZOO_READINESS_2026-12-16.md](audits/H1_PRIOR_ART_MODELZOO_READINESS_2026-12-16.md).

**Important correction:** the previous handoff treated external pretrained/model-zoo weights as inaccessible and the public lineage-documented population as an unresolved blocker. That was too broad. The public ModelZoos dataset provides multiple downloadable model zoos (CC-BY 4.0 per its repository README), including CIFAR-10 CNN-s and other image families, with loader code and model metadata. A small 44.8 MB CIFAR-10 CNN sample is listed in the SANE/ICML-2024 sample release; larger ResNet samples are 5.1–5.2 GB. Dataset existence is confirmed; whether metadata supports the strict lineage-disjoint split must be audited before scoring.

**Prior-art correction:** H1's broad proposition is already directly studied. Falk et al. (ICLR Workshop 2025, arXiv:2504.10141) investigate heterogeneous model zoos and zero-shot generation of unseen model weights. Falk et al. (arXiv:2510.02096) report a single WSL backbone trained on heterogeneous public model-hub checkpoints and generation across 30+ architecture/dataset pairs. Do not claim novelty for heterogeneous WSL, cross-architecture representation, or zero-shot weight generation generally. ORIGIN's possible gap is narrower and must be verified against exact protocols: full executable target weights with no target samples, target-family checkpoints/anchors, target-head fitting or gradient updates, under held-out task conditions AND source lineages, beating the published MultiZoo/SANE method and strong retrieval/interpolation/PCA/ridge baselines.

**Evidence ledger addition:**
- Public ModelZoos dataset and loader: available; artifact/license links documented; metadata split quality not yet audited.
- Heterogeneous WSL prior art: direct overlap confirmed; full paper/code protocol comparison still required.
- No fresh training or benchmark score this cycle. HF model-search invocation unavailable and no local dataset/runtime mounted. Do not report a performance result.
- Experiment 45/46, covariance compression, Experiment 27, and prior negative audits retain their original classifications. None is upgraded to H1 evidence.

**Next discriminating action:** retrieve and hash the small CIFAR-10 CNN-s sample, inspect its metadata for training-seed/configuration lineage, then preregister a strict no-target-information split. Reproduce the closest SANE/MultiZoo baseline first. If metadata cannot support held-out lineages or the published implementation cannot be run within free CPU/memory limits, record the blocker and do not substitute a random split as lineage-disjoint.

## Additional branch
| Branch | Commit | Evidence / decision |
|---|---|---|
| research/h1-prior-art-modelzoo-audit | pending final verification | 16 Dec: prior-art correction; public ModelZoos/SANE artifacts identified; no training scores; strict H1 gap narrowed and next reproduction specified |


## 2026-12-16 — CIFAR-10 sample readiness audit

- Audit: `audits/CIFAR10_SAMPLE_LINEAGE_READINESS.md` on `research/cifar10-sample-readiness-audit`.
- The 44.8 MB Zenodo CIFAR-10 CNN sample is explicitly a rapid pipeline sample, not the exact paper models. Epoch 21–25 files must not be counted as independent lineages unless provenance proves distinct training runs.
- Verdict: suitable conditionally for loader/replay smoke tests; not certified for confirmatory H1. Download, MD5 verification, archive inventory and run-ID grouping remain unperformed because the dataset download/API route was unavailable this cycle. Do not report model scores or lineage counts.
- Next discriminating step: verify archive MD5 and metadata, group by independent training run, then run lineage-held-out retrieval/PCA/ridge/SANE comparisons only if at least five source and three target lineages are identifiable. Freeze scoring before held-out evaluation. Keep adaptation/distillation separate from strict weight-only synthesis.


## 16 December 2026 — independent covariance-pilot gate audit

- Audit: `audits/COVARIANCE_PILOT_INDEPENDENT_GATE_AUDIT.md` on `research/covariance-pilot-independent-gate-audit`.
- Reviewed pinned pilot commit `89d676a3e6c17d511ae560a96b09a43197a4e1cb`, its frozen protocol, source diff, aggregate per-configuration report and focused tests/replay claims.
- The predeclared 32-unit gate requires >=10% lower logit NMSE than both isotropic and random-prior controls in every configuration. Published means: digits MLP 0.015041 vs 0.021108/0.020665 (passes); digits CNN 0.246666 vs 0.270063/0.286404 (8.7% improvement vs isotropic; fails); cancer MLP 0.000725 vs 0.000696/0.001086 (worse than isotropic; fails). Overall gate failed.
- Taxonomy correction: this is teacher-dependent shallow ReLU feature selection plus ridge readout (function approximation/compression), not strict H1 synthesis. Real-probe comparator uses 256 unlabeled target-training examples and is calibration/adaptation. CNN dense representation at width 32 is 2,378 scalars vs 1,024 original parameters, so it is not compression at that width. Timing excludes Gram construction and teacher training; no lifecycle conclusion.
- No new model scores, local rerun, or per-seed raw archive verification in this audit. The aggregate results remain source-reported. Three focused tests and three export replays were reported by the pilot; parent full suite was not run.
- Decision: stop covariance-heuristic tuning on this proxy; do not relabel it H1. Return to the public checkpoint archive/lineage verification gate. Strict H1 remains unsupported, not disproven.
- Literature anchors reviewed: SANE (ICML 2024, https://proceedings.mlr.press/v235/schurholt24a.html); heterogeneous model-zoo WSL (arXiv:2504.10141, https://arxiv.org/abs/2504.10141); weight-generation memorization audit (CVPR 2026, https://openaccess.thecvf.com/content/CVPR2026/papers/Zeng_Generative_Modeling_of_Weights_Generalization_or_Memorization_CVPR_2026_paper.pdf).
- No training/download/private data/paid compute. Main untouched; no merge, force-push, or settings changes.
