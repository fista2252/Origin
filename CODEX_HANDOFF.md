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


## 16 December 2026 — independent pair-comparator cluster audit

- Added branch `research/donor-pair-clustered-audit` from main `6a5cb7d60c7142c099a1cedc4b66fbe724558ca9`.
- Recomputed paired group-level uncertainty for Experiment 09 pair tasks against Opus Bayes using 12 target groups, averaging two task seeds within each group and bootstrapping groups (50,000 draws; seed 20261216). At 32 labels: compiler-minus-Bayes +0.000112823 NMSE, 7/12 groups favor compiler, 95% interval [-0.000714081, +0.001284875]. At 64 labels: -0.000224312, 11/12 groups favor compiler, interval [-0.000347436, -0.000096303].
- Decision: no clear compiler advantage at 32 labels; a small conditional within-donor-bank advantage at 64 labels. Same donor population is reused, so this is not independent source-zoo replication. The 103k-donor result remains few-shot composition/head fitting, not strict H1.
- Reproduction files: `audits/donor_pair_clustered_audit/PROTOCOL.md`, `clustered_audit.py`, `results.json`, and `README.md`. Input CSV blob SHA `fe6b45bf3b56f819ba167a3fce6d0dc04f94157d`.
- Next discriminating experiment: repeat the frozen pair-task comparison on at least three independently trained donor banks with new target groups, keeping the comparator basis and target support identical; cluster uncertainty hierarchically by donor bank then target group. Do not spend on a broad rerun until independent banks are available. Strict H1 still requires the separate zero-target-anchor, zero-target-example synthesis protocol and lineage-disjoint target families.


## 16 December 2026 — correction to pair-audit medians

- Independent parsing of main's Experiment 09 CSV (blob SHA `fe6b45bf3b56f819ba167a3fce6d0dc04f94157d`, 1,408 rows) found that the two median values in the prior pair audit's results JSON/protocol were not the medians of the 12 group-level deltas. Correct medians: pair/32 = -0.00010363487821026971; pair/64 = -0.00024553263340871406. The prior values were individual group deltas.
- Means and group-win counts independently rechecked: pair/32 mean delta +0.00011282315149736192, 7/12 groups favor compiler; pair/64 mean delta -0.00022431182971407838, 11/12 favor compiler.
- The previous bootstrap intervals are not re-certified in this correction. No model training or scoring was performed. Substantive conclusion remains no clear advantage at 32 labels and a small conditional within-bank advantage at 64 labels; this is few-shot composition, not strict H1.
- Reproduction: `audits/pair_audit_median_correction/verify_pair_audit_medians.py` against main's frozen CSV.
- Next: execute the prior bootstrap reference in a Python runtime, then prioritize independent donor-bank replication. Do not represent this correction as new model-performance evidence.


## 18 December 2026 — independent paired-bootstrap reproduction

- New branch: `research/pair-bootstrap-reproduction-2026-12-18`, based on the median-correction research branch; main was not used as a write target.
- Re-read the historical `research/codex-handoff-45-46/CODEX_HANDOFF.md`, main hypotheses/journey/checklist, canonical pair audit handoff, corrected median report, and latest H1/corpus/covariance audit ledgers.
- Retrieved canonical `experiments/09_donor_compiler/results.csv` from main (blob SHA `fe6b45bf3b56f819ba167a3fce6d0dc04f94157d`); counted 1,408 data rows and checked 12 target groups × seeds 40109/40111 × both methods in each support condition.
- Re-executed the frozen 50,000-resample group bootstrap with Python 3.13.5 and seed 20261216. 32 labels: mean paired delta +0.00011282315149736192, median -0.00010363487821026971, 7/12 wins, 95% interval [-0.000709508168889895, +0.0012771494721614024]. 64 labels: mean -0.00022431182971407838, median -0.00024553263340871406, 11/12 wins, interval [-0.0003470143012193044, -0.00009705739814633886].
- Reproduction boundary: source rows were independently parsed in the GitHub-connected JavaScript runtime; exact group deltas were passed to Python for the frozen bootstrap. The committed standard-library script was not run end-to-end against a local checkout because the container could not resolve github.com. See `audits/pair_bootstrap_reproduction/REPORT.md` for full disclosure and command.
- Decision: the 32-label interval crosses zero; 64-label interval excludes zero but reflects one reused synthetic donor bank. No new model training/scoring and no strict H1 evidence. Experiment 09 remains few-shot composition with target labels and a fitted interaction head, not weight-only synthesis.
- Next discriminating work remains a genuinely independent donor-bank replication, only when at least three independent banks and fresh target groups are available. Do not multiply episodes from the existing bank and call them independent.
- No paid compute, external spending, private samples, secrets, untrusted checkpoint execution, main writes, merge, or force-push.
