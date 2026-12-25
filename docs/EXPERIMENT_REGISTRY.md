# ORIGIN experiment registry

**Single source of truth for what has already been run.** Consolidated on 18 December 2026 from all 62 `research/*` branches, which are now merged into `main`. Every branch head is also preserved as a tag `archive/2026-12-18/<branch-name>`. Nothing was deleted.

## Rules for every agent (read before starting work)

1. **Search this file first.** If your planned experiment or audit matches a row below, do not rerun it. Only rerun when the row says *open* or *blocked* and you can remove the stated blocker.
2. **Re-auditing finished statistics is not new work.** Experiment 09's pair statistics have already been audited 12 times (rows A1–A12). Do not add another audit of the same numbers.
3. **Branch from current `main`.** Add one row to this registry in the same branch: what was run, the result, status, and where the artifacts are.
4. **Edit the canonical handoff (`CODEX_HANDOFF.md` at the repository root).** Do not fork it per branch. Old per-branch versions are archived in `docs/archive/handoffs/`.
5. **Only report what actually executed.** If your environment cannot execute code or reach the network, say so in one line and stop. Do not produce another literature or arithmetic audit as a substitute.

Status key: **NEG** = ran, gate failed (do not repeat as-is). **POS** = ran, gate passed. **PART** = partial or reduced-scope. **BLOCKED** = not run; blocker stated. **AUDIT** = no new model evidence, a check of existing numbers or source code. **OPEN** = unresolved question.

## Project status: paused (25 December 2026)

The owner paused the project after exp 59. Do not start new experiments unless the owner resumes it.

| Wing | Status | Conclusion, or what is missing |
|---|---|---|
| Frozen model library (47, 50, 51, 53–55, 58, 59) | **Closed** | Beats training from scratch with few labels, which was already known. Loses to fine-tuning the same models at equal inference cost (59). |
| Small-CNN donor scaling (56, 57) | **Closed** | At 32 labels, gains stop at about 32 donors. Relevance matters more than diversity. |
| SFS atoms, codebooks, shared subspaces (60, 61) | **Closed** | Negative for networks trained from scratch. |
| Weight-space merging (52, SFS-021) | **Closed** | Far worse than combining outputs. |
| Checkpoint statistics and trajectories (15–22, 29–32, 37, 41) | **Closed** | Storing the statistics directly is cheaper. |
| Cross-architecture transfer, circuit compression (43–46) | **Closed** | Gates failed. |
| Model selection, then fine-tuning | **Open: first test if resumed** | Fine-tune and average a fixed trio (DINOv2, CLIP, SigLIP) on the exp 59 episodes and compare with the library's picks (.840). If the picks do not win, this wing closes too. |
| H1, weights with zero target data (13, 27, 48) | Parked | Unsupported, not disproven. Never run on a large public checkpoint corpus. |
| Mixed-modality library, learned router | Parked | Never tested. |
| Pruning (DP, DT, WC, BC) | Parked | Small positive result on digits only. |
| Self-evolving topology | Parked | Idea only (`IDEAS_BACKLOG.md`). |

## Hypothesis status

| Hypothesis | Status |
|---|---|
| H1: heterogeneous source weights improve strict zero-target-information, zero-update weight synthesis | **Unsupported, not disproven.** Every strict test so far lost to homogeneous sources (exp 13, exp 27). Blocked on a licensed, lineage-documented public checkpoint corpus. |
| H2 | Open; SFS-001 passed hand-authored shared-primitive expressivity only. Automatic discovery, neural-network construction and transfer remain untested. |
| H4/H6, 10x lifecycle gate (V1) | Open. Lifecycle cost gate failed in exp 41. |

## Experiments with real measurements

| ID | Branch | What was tested | Result | Status |
|---|---|---|---|---|
| 09 | main | Donor compiler: compose frozen donors with a fitted head, 32/64 target labels | 96/96 pair and triple trials < 0.05 NMSE; matched random/unrelated banks 0/96; saturating links 5/32. One synthetic domain, one donor bank. | POS (restricted) |
| 11 | solver-independent-pilot | Nonlinear head selection over 3 independent donor populations | Saturating tasks 24/24 (was 3/24); pair/triple unchanged; trained banks beat random/unrelated. | POS (synthetic grammar only) |
| 12 | fast-solver | Batched algebraic head fitting | 5.07x faster median head fit, same 94/96 passes. Not a lifecycle saving. No noise-robustness gain. | POS (speed only) |
| 13 | checkpoint-transport | Weight-only checkpoint transport on real digits, homogeneous vs heterogeneous auxiliaries | H1 fails: homogeneous 94.01% beats heterogeneous 93.25%; known inverse warp 96.97%; target-trained 99.82%. | NEG |
| 14 | learned-neuron-span | Learned-neuron residual transport under occlusion/blur | Coverage selection does not beat unchanged anchor meaningfully (90.25% vs 89.02%); scratch 99.16%. | NEG |
| 15 | checkpoint-tomography | Recover ridge sufficient statistics from multiple checkpoints | Exact with diagonal-penalty checkpoints (54/54); full Gram fails on diabetes (rank 32). Direct statistics are cheaper. | PART (math identity) |
| 16–18 | trajectory-lab | Training-trajectory inversion and forecasting | Single-trajectory gate fails; minibatch 0 passes; forecast does not beat hold. Active probes work only for quadratic heads. First run had a preprocessing bug (preserved). | NEG |
| 19 | queue-19-42 | Statistics vs checkpoints | Storing statistics directly is smaller and faster. | NEG |
| 20 | queue-19-42 | Optimal probe budget, 10x compression | Smallest payload 19–40% of dense; no 10x. | NEG |
| 21 | queue-19-42 | Stochastic objective recovery | Numerically works; loses on cost to direct covariance. | NEG (cost) |
| 22 | queue-19-42 | Quantization and metadata recovery | fp16 fine; int8 fails 1% threshold; unknown LR non-identifiable. | PART |
| 23 | queue-19-42 | Independent learned representation transfer | Learned ridge 87.24% vs raw RBF 96.53%. | NEG |
| 24 | queue-19-42 | Capability transplant digits 0–4 to 5–9 | Learned probe 87.24% vs scratch 95.42%. | NEG |
| 25 | queue-19-42 | Function-preserving width expansion | Exact, but random expansion equally good. | PART |
| 26 | queue-19-42 | Symmetry-aware weights / matching | Weight matching 99.02% (established method, not new). | PART |
| 27 | queue-19-42 | **Strict zero-anchor conditional generator (H1 pilot)** | Heterogeneous 0.7322 vs homogeneous 0.6513 mean NMSE; heterogeneous worse on 37/54 episodes and every family. | NEG |
| 28 | queue-19-42 | Useful diversity (coverage selection) | Loses to nearest on product family. | NEG |
| 29 | queue-19-42 | Donor trajectory alignment | Does not beat hold. | NEG |
| 30 | queue-19-42 | Learned optimizer in function space (proxy) | Gate failed. | NEG |
| 31 | queue-19-42 | Training-process identification | LR/objective scaling non-identifiable (proof). | PART |
| 32 | queue-19-42 | Nonlinear local secant | Median HVP relative error 0.77; not accurate. | NEG |
| 33 | queue-19-42 | Controlled deep feature composition | Zero-shot 50% (chance); learned ridge below random/RBF. | NEG |
| 34–36 | queue-19-42 | Real pretrained adapters, cross-lineage transport, multimodal zoo | Not run: no accessible weights, DNS to Hugging Face failed. | BLOCKED |
| 37 | queue-19-42 | Nonlinear head sufficient statistics | Local Taylor only; test loss worse than masked. | NEG |
| 38 | queue-19-42 | Unseen-task information audit | Proof: same source evidence admits opposite unseen semantics. | PART (theory) |
| 39 | queue-19-42 | Construction grammar out-of-grammar | Sparse 0.3350 vs tuned RBF 0.2643. | NEG |
| 40 | queue-19-42 | Parameter-scale audit | Blocked by failed upstream gates. | BLOCKED |
| 41 | queue-19-42 | Complete lifecycle accounting | Payload 12–43x smaller, wall time not 10x faster. | NEG (cost) |
| 42 | queue-19-42 | Independent final replication | Needs external evaluator and 3 successful families. | BLOCKED |
| 43 | cross-architecture-43-44 | Affine bridge / paired-response head transfer CNN↔MLP | Fails gate; affine ridge stitching is exactly ridge logit distillation. | NEG |
| 44 | cross-architecture-43-44 | Synthetic data-free probes with recipient coverage | Fails gate. | NEG |
| 45–46 | codex-handoff-45-46 | Analytic Gaussian-ReLU circuit compression of MLP/CNN | MLP 96.30% vs teacher 96.77%; CNN 84.01% vs 95.97% (below 95% retention gate). Raw per-seed artifacts were in a chat ZIP and are **not in the repo**. | NEG |
| AT | active-task-specification | Active query identification over a 112-classifier library | In-library: 100% at 8 answers. Out-of-library XOR: about 85% confidence at about 47% accuracy, worse than passive baselines. | PART |
| WC | weight-covariance-pilot | Teacher-weight covariance prior for pruning | Gate failed: digits MLP passes; CNN 8.7% (needs 10%); cancer 4% worse. Do not tune this heuristic again. | NEG |
| BC | breast-cancer-distribution-aware-pruning | Empirical vs analytic-Gaussian calibration pruning, breast cancer | Mixed: better at 16 units, marginally worse at 32. 3 seeds. | PART |
| DP | digits-source-covariance-pruning | Source-input empirical Gram pruning on digits MLP | 49–54% lower teacher-logit NMSE vs isotropic, 5/5 seeds. | POS (pruning, not H1) |
| DT | digits-covariance-architecture-transfer | Precommitted second architecture/split replication of DP | Directional replication passed at 12 units (3/3), 2/3 at 24 units. Same dataset, n=3. | POS (modest) |
| SFS-001 | research/sfs-001-shared-function-substrate | One hand-authored typed primitive vocabulary composed into addition and image-rotation graphs on bundled public scikit-learn digits | Addition 100/100 exact; rotation RMSE 1.6605439865e-16 over 5,391 image-angle cases; both graphs <=4 nodes; ablations fail closed. Expressivity only; no discovery or neural-network reconstruction. | POS (expressivity only) |

## Preflights and protocol designs (no scoring yet)

| ID | Branch | What | Status |
|---|---|---|---|
| P1 | five-bank-seed-preflight | Five independent donor-bank truth/input seeds; no overlap | Done; next step is the actual five-bank run |
| P2 | five-bank-paired-control-design-audit | Paired relevant/unrelated control design | Done |
| P3 | five-bank-hierarchical-rng-audit | Corrected 40-seed hierarchical RNG plan | Done, supersedes P1/P2 seed plan |
| P4 | strict-h1-corpus-gate-audit | Fail-closed corpus eligibility validator (5 source / 3 target lineages, checksum) | Done; use this gate |
| P5 | cifar-sample-lineage-provenance-audit | First manifest validator | Superseded by P4 (was fail-open) |

## Audits of existing results (do not repeat)

Experiment 09 pair statistics, canonical values: 32 labels mean +0.000112823 (7/12 compiler wins, no advantage, exact sign-flip p = 0.934); 64 labels mean −0.000224312 (11/12 wins, p = 0.0078, Holm 0.016). Medians −0.000103635 and −0.000245533.

| ID | Branch | Finding |
|---|---|---|
| A1 | donor-pair-clustered-audit | Original bootstrap. Its published medians are wrong (the output does not match what its own script computes). Intervals unverified. |
| A2 | pair-audit-median-correction | Corrected medians (canonical). |
| A3 | pair-bootstrap-reproduction-audit | Bootstrap on extracted deltas; intervals differ slightly from A1. |
| A4 | pair-bootstrap-independent-rerun | Same; marked reproduction gate FAILED/unresolved. |
| A5 | pair-bootstrap-reproduction-2026-12-18 | Same as A3. |
| A6 | pair-csv-independent-crosscheck | JS re-parse; point estimates reproduce exactly. |
| A7 | pair-median-csv-repro-2026-12-18 | Same as A6. |
| A8 | experiment09-exact-paired-inference-audit | Exact sign-flip test (values above). **Use this instead of the bootstrap.** |
| A9 | donor-pair-leave-one-group-audit | 64-label effect survives leave-one-group-out. |
| A10 | donor-pair-nested-bootstrap-audit | Nested bootstrap variant. |
| A11 | canonical-pair-audit-protocol | Source-of-truth decision for pair values. |
| A12 | donor-compiler-row-audit | 1,408 rows, 11 methods, 128 rows/method. |
| A13 | donor-bank-generator-lineage-audit | Exp 09's 12 donors share one generator seed: results are within one bank, not cross-bank. |
| A14 | target-common-mode-offset-audit | Exp 09 noise is one common-mode offset per episode, not iid label noise. |
| A15 | h1-pilot27-audit, h1-paired-delta-audit | Exp 27 re-analysis: heterogeneous worse 37/54. |
| A16 | covariance-pilot-independent-gate-audit, covariance-pilot-seed-aggregation-audit | WC gate failure confirmed per seed. |
| A17 | circuit45-46-math-audit, 45-46-independent-repro-audit, 45-46-evidence-completeness-audit | 45–46 math checks pass; full reproduction blocked by missing ZIP. |
| A18 | digits-covariance-inference-boundary-audit | DT arithmetic correct; n=3 too small for population claims. |
| A19 | active-spec-repro-audit, active-library-mismatch-audit | Active task spec: 2% likelihood floor at "0% noise"; closed-world confidence is not calibrated. |
| A20 | modelzoo-lineage-loader-audit, modelzoo-cross-dataset-init-lineage-audit, modelzoo-init-lineage-proof-audit | ModelZoo MNIST/Fashion-MNIST same seeds likely share initialization (source-level only). The "6/6 cross-dataset match" was a self-comparison; corrected. |
| A21 | v1-lifecycle-cost-audit | V1 lifecycle gate still open. |
| A22 | h1-evidence-taxonomy-audit, h1-information-boundary-clarification, strict-h1-claim-boundary-audit | Defines what counts as strict H1; nothing so far qualifies as positive H1 evidence. |
| A23 | handoff-ledger-refresh, handoff-branch-coverage-audit, codex-handoff-45-46, canonical-pair-audit-protocol | Handoff bookkeeping only; superseded by this registry. |

## Literature and corpus discovery

| ID | Branch | Finding |
|---|---|---|
| L1 | h1-prior-art-modelzoo-audit, h1-public-lineage-readiness | Model zoos and SANE exist; broad premise overlaps prior work. |
| L2 | multizoo-zero-shot-protocol-audit, sane-zero-shot-boundary-audit | MultiZoo-SANE uses target anchors and selection, so it is not strict H1. Use as a baseline. |
| L3 | dec-2026-weight-generation-prior-art, strict-h1-prior-art-discriminating-review | Config2Weights, Weight Space Reasoning, NNiT, D2NWG, SANE. ORIGIN's gap is matched, lineage-disjoint, strict zero-update synthesis. |
| L4 | cifar10-sample-readiness-audit | 44.8 MB Zenodo CIFAR-10 sample (MD5 `7d210344db91280ee0943dae089188b0`): epochs are not independent lineages; never downloaded. |
| L5 | public-cifar-modelzoo-corpus-discovery | **Best current corpus lead:** `weightspacelabs/eval-zoo-resnet18-cifar10` (10 seeds × 51 epochs, CC BY 4.0) and `weightspacelabs/eval-zoo-vit-cifar10` (MIT, ~86 GB, do not download in full). |
| L6 | dec18-public-corpus-blocker-review | Root cause of the stall: the agents' execution container cannot resolve github.com. |
| I1 | ideas-substrate-and-self-evolving-topology | Two untested ideas from the author: computational substrate below weights; self-evolving topology. See `docs/IDEAS_BACKLOG.md`. |

## Open issues

1. **Bootstrap intervals for exp 09 (A1–A5) are unverified.** The committed scripts have never been run end-to-end against the CSV. Use the exact sign-flip test (A8) instead. Resolving the bootstrap needs one execution of `audits/pair_bootstrap_independent_rerun/bootstrap_audit.py experiments/09_donor_compiler/results.csv` with stdout saved, and nothing more.
2. **Exp 45–46 raw evidence is missing.** It was in a chat-supplied `ORIGIN_Circuit_45_46.zip`. Upload that ZIP or mark the experiment as summary-only.
3. **Remote checkpoint access is blocked for the cloud agents only.** On the owner's PC (19 Dec) Hugging Face works: CIFAR-10 was fetched from the `uoft-cs/cifar10` mirror for exp 55, so corpus preflights can run there. Original note: the agent execution environment cannot resolve github.com or Hugging Face. SFS-001 was executable because its public dataset is bundled with scikit-learn; this does not unblock model-zoo checkpoint experiments.

## Next experiments (historical list; the project is paused, see Project status above)

1. **ResNet-18 CIFAR-10 corpus preflight (L5)** once remote files can be fetched: manifest, checksums, safe loading of one final checkpoint per seed, then P4. If it passes, run strict H1 with homogeneous/heterogeneous generators, retrieval, aligned interpolation, PCA/ridge, random controls and target-trained reference.
2. **SFS-002 automatic primitive discovery** as the next self-contained H2 discriminator; freeze a held-out task suite and compare to typed DSL/program-synthesis and symbolic-regression baselines.
3. Revisit exp 49 only under the frozen expanded-baseline protocol. Exp 47 five-bank replication is complete. Pruning remains a separate track, not H1.

## Added 18 Dec 2026 (local runs on a GTX 1660 Ti PC; all verified by an adversarial agent)

| ID | Experiment | Status | Result |
|---|---|---|---|
| 47 | Five-bank replication of exp 09 | **POS** | Trained compiler beats random and unrelated donors, and every baseline, in 5/5 independent banks at 32 and 64 labels. The gate was frozen in commit `ba06ac0`. |
| 48 | Strict H1, digits model zoo | **POS (narrow)** | Zero-shot hypernetwork AUC 0.974 vs retrieval 0.896 and interpolation 0.963, 5/5 seeds. The edge over interpolation is small (56/100 targets), and a linear ridge map nearly matches it. Heterogeneous vs homogeneous: PARTIAL 4/5, confounded by coverage. |
| 49 | Exp 09 compiler on real digits | **NEG** (gate) | Probability-output donors blow up under standardisation (median NMSE up to 4355). A post-hoc clipped-logit variant wins all 60 contrasts but is not pre-registered. Rerun it with a frozen gate. |
| 50 | Distractor donors | **POS** (loose gate) | With 36 distractors at 64 labels, exact-group recovery is still 46–47/48 and NMSE is unchanged. At 32 labels, pair recovery drops (19→11–15 of 24); that drop was not gated. |
| 51 | Donor-quality curve | **POS** | Donors at probe NMSE 0.04–0.07 still give a compiler NMSE of 0.11–0.16 vs a support MLP's 0.71–0.79 (3/3 seeds). The advantage is lost at probe NMSE ~0.3. |
| 52 | Weight-space merging | **NEG** | Zero-shot task arithmetic is 176–275× worse than function-space composition, and support-fit merges lose to single-donor retrieval. |
| A24 | Bootstrap scripts executed | AUDIT | The two scripts agree with each other, but neither committed results.json matches its script. See `audits/bootstrap_executed_2026-12-18/`. |

**Next (from the critic, `docs/SWARM_CRITIQUE_2026-12-18.md`):** add a ridge/logistic baseline over *all* donor outputs and hidden features. Test targets outside the compiler's grammar. Rerun 49 with a frozen logit gate. For H1, test targets with new semantics, not just recombinations.
| 53 | All-donor dense baselines + off-grammar targets | **POS** (in-grammar) | Sparse selection beats ridge, lasso and elastic net on all donor outputs, and ridge on donor hidden features, in 5/5 banks: 0.007 vs best dense 0.140 at n=32 and 0.006 vs 0.068 at n=64. The win is partly built in (the targets use the compiler's own grammar). Off-grammar: small wins on ratio, compose and link; loses on max3 and sin_sum; clearly loses on unrelated targets, where ridge on donor hidden features wins. |
| 54 | Exp 49 rerun, logit fix frozen | **PARTIAL** | On fresh seeds it beats the random and unrelated banks and all pixel baselines, 60/60. It does NOT beat dense ridge over the same 12 real donors (14/20 medians ≤ 0). It wins only on multiplicative (gated) targets, 20/20. On real data most of the gain comes from the donors, not from sparse selection. |
| 55 | Real CNN zoo on CIFAR-10 (16 donors, 2 held-out classes) | **POS** | The frozen zoo beats a scratch CNN and pixel logistic at 32 and 128 labels: 6/6 in-library cells and 6/6 cells with novel held-out classes. Controls pass 12/12. Dense logistic over all donor logits is the best combiner (8/12 cells); sparse compiler 1/12; fine-tuning 0/12. Margin over scratch: +0.06–0.10 AUC at n=32, +0.02–0.05 at n=128. Caveats: scratch and fine-tune are untuned; the unrelated control is weak; only 5 novel tasks per seed. Data is CIFAR-10 from the Hugging Face `uoft-cs/cifar10` mirror. Running cuDNN BatchNorm with cuDNN off gives a 8–10× speedup on a GTX 1660 Ti. |


## Added 19 Dec 2026 — cross-family transfer and runtime check

| ID | Branch | What was tested | Result | Status |
|---|---|---|---|---|
| XF1 | research/cross-family-transfer-2026-12-19 | Source-selected 16-atom transfer across six synthetic semantic families; 10 variants/family; full dictionary and modest MLP controls | Transfer reached GREEN on 7/60 cases; full hand-designed dictionary 42/60; MLP 0/60. Transfer had 480 source + 192 target observations vs 192 target observations for other methods, yet usually lost. No primitive discovery or weight synthesis. | NEG (transfer robustness) |
| ENV1 | research/runtime-blocker-ledger-2026-12-19 | Runtime DNS reachability check for the public checkpoint-corpus preflight | Python 3.13.5 CPU runtime available (3 CPUs, ~4.97 GB free RAM), but DNS resolution failed for both github.com and huggingface.co. GitHub connector reads worked; local runtime cannot clone/download the required public corpus. No model experiment executed. | BLOCKED |

**Decision after XF1** (renumbered from "53" to avoid clashing with experiments/53_all_donor_baseline): Do not repeat the same source-selected transfer. The next discriminating test, once corpus access is restored, is the frozen strict-H1 ResNet-18 CIFAR-10 corpus gate (P4), then the full matched comparison only if the corpus passes. For the separate atom-transfer track, any future run must add a random 16-atom control and equalize total source+target query budgets; it must not be presented as H1.

| SFS-AUDIT-01 | parallel-substrate-audit-2026-12-18 | 50 parallel synthetic falsification cases: SCALE rewrite, alpha-renaming, fixed-probe collisions, primitive payload/compute accounting, basis-conditioned symbolic regression, toy decoder templates, attention semantics, out-of-grammar approximation, sample-count sensitivity. | SCALE additive rewrite false 5/5; fingerprint collision 5/5; alpha-renaming canonicalization 5/5 in tiny DAG; primitive parameter-only budget shown gameable; symbolic recovery/decoder only toy and basis/template-conditioned. No H1 or general weight synthesis evidence. | PART (synthetic audit) |

| SFS-BLIND-PREFLIGHT-01 | blind_discovery_preflight_2026-12-18 | Three hidden-function families (Bessel J0, modular arithmetic, softmax attention); 5 MLP seeds each, 15 concurrent trials. | MLP median MSE: Bessel 0.07795; modular 10.1823; attention 0.03051. Baseline preflight only; no discoverer scored. | BASELINE ONLY |

| SFS-DISCOVERERS-01 | three-discoverers-exploratory-2026-12-18 | Mathematical-program search, behavioural/invariance probing, and MDL candidate selection across Bessel-like scalar, modular arithmetic, and weighted-set functions; 9 primary + 6 transfer runs. Exact modular/weighted-set fits and transfer; MDL scalar approximation loses extrapolation accuracy. Candidate grammar contained target structures; no process isolation; exact query vectors not retained. | PART (exploratory grammar-conditioned; not blind primitive discovery) |


| SFS-GRAMMAR-STRESS-64 | parallel-substrate-audit-2026-12-18 | 64 concurrent CPU trials: 3 grammar-conditioned discoverers × 8 synthetic functions × 2 seeds, plus 16 MLP references. Shared scorecard rules added. | MDL passed strict test+extrapolation gates on polynomial and cubic-cross; behavioural passed cubic-cross. Most other methods/tasks failed extrapolation or were partial. Full per-seed CSV and reproduction script committed. | PART (exploratory grammar-conditioned; not blind discovery) |


## Added 20 Dec 2026 — consolidation of 40 branches (exp 56, SFS-002…025, Kaggle runs)

Every branch is preserved as tag `archive/2026-12-20/<branch>`. SFS files that branches wrote at the repo root are now under `research/<branch>/`. Kaggle outputs are under `kaggle-results/`. For run 20261219T190732Z only README, metadata and provenance were kept; it was a 685-file snapshot of older experiment outputs, and the full copy is in its archive tag.

| ID | Location | What | Result | Verdict |
|---|---|---|---|---|
| 56 | experiments/56_donor_scaling | CIFAR-10 donor library 16 vs 32 vs 64, 3 seeds, exp-55 tasks | Dense combiner AUC at 32 labels: known classes 0.964→0.970→0.970, unseen 0.894→0.902→0.900. Random-donor control keeps rising (0.704→0.724→0.735 unseen). Sparse 3-donor compiler falls with size (unseen 0.861→0.841→0.836). | PART — library still beats scratch (+0.09–0.12); same-dataset library saturates at ~32 donors. d16 ran before the donor-uniqueness fix (829a29d); d32 used the protocol-fix run; d64 ran on Kaggle (2× T4). |
| 57 | experiments/57_ceiling_diversity | Ceiling + diversity: CIFAR-10 libraries 16/32/64 at 32–2048 labels; mixed libraries with CIFAR-100/SVHN donors; 4 seeds (Kaggle) | Unseen classes, dense: same64 − same16 = +0.019 (n=32) … +0.013 (n=2048), error −28% at 2048. mix32 ≤ same32 everywhere; mix64 ≈ same64. Scratch catches dense at 2048 labels (.969 vs .967); feat_probe .978. | PART — more donors help when labels allow (label bottleneck, not data); off-domain diversity at equal count does not help; relevance matters. One CNN architecture only. |
| 58 | experiments/58_library_vs_foundation | 24 frozen public timm models (CNN, ViT, MAE, BEiTv2, EVA02, CLIP, SigLIP, DINOv2) on 6 targets (DTD, EuroSAT, RESISC45, GTSRB, Pets, HAM10000), 5/10/25 shots, 3 draws (Kaggle) | top3_cv_concat beats best of select_cv / DINOv2-B linear / DINOv2-B fine-tune on 5/6 datasets (+1.1 to +2.3 balanced-accuracy points; loses GTSRB −1.5). Paired: 45/54 episodes vs fine-tune, 47/54 vs oracle single model. stack_all 3/6. Edge over fine-tune: +6.8 pts at 5-shot, −0.5 at 25-shot. | POS — gate passed (pre-registered ≥4/6); small margins; ~3× inference params; fine-tune baseline is DINOv2, not the selected model. **Superseded by exp 59: the win over fine-tuning does not hold.** |
| 59 | experiments/59_equal_compute | Exp 58 library vs fine-tuning the same models it selects, single and 3-model ensemble (equal inference cost); same 54 episodes, 162 fine-tune jobs (Kaggle) | Integrity 162/162. Mean balanced accuracy: ft_top3_ensemble .840, library .804, ft_selected .804, DINOv2 fine-tune .778. G1 FAIL: library beats the ensemble on 1/6 datasets. G2 PASS: beats ft_selected on 5/6. G3 FAIL: 6/18 episodes at 5-shot. | NEG — frozen reuse does not replace fine-tuning. Whether the library's *selection* helps is untested (no fixed-trio control). |
| 60 | experiments/60_sfs_atoms | SFS atom suite: 1-D functions, PCA / dictionary / neuron / atom-algebra atoms from 180 sources vs RBF, polynomial, scratch MLP and multitask fine-tuning; in-family, held-out families, compositions; 24 seeds (Kaggle) | All 7 gates fail: held-out families 1/24, composition 4/24, beats fine-tuning 0/24. Learned atoms are worse than random atoms out of family (.53 vs .32 NMSE); a 20→540 source library does not help. Review: unequal tuning weakens G2 (vs equally tuned rbf_src, neuron atoms tie). | NEG — atoms are an in-family prior only |
| 61 | experiments/61_neuron_codebook | K1: shared neuron codebook across 50 aligned MLPs (Fashion-MNIST, CIFAR-10, 3 populations each), spherical k-means on unit incoming vectors, vs per-model codebooks and a shared weight subspace at equal bits (Kaggle) | No shared vocabulary in deep layers: a single network already needs all 256 codes, K grows ~linearly with the number of networks (exponent 0.86–0.90), 256 shared codes lose 28–53 pts, unseen networks lose 29–32 pts. Shared subspace needs full rank in deep layers. G1/G2/G3 0/6 on both datasets. | NEG — SFS closed as a substrate claim |
| SFS-015 | research/sfs-015-automatic-dictionary-discovery | Automatic dictionary discovery, 30 seeds | Median NMSE: PCA 0.129, RBF 0.179, NMF 0.219, dictionary 0.263, polynomial 0.354, random 1.43 | PART (synthetic) |
| SFS-016 | research/sfs-016-source-target-distance | Transfer vs source/target overlap, 32 seeds | No clean monotone trend; RBF often best | PART (synthetic) |
| SFS-017 | research/sfs-017-unseen-composition-depth | Composition depth 1–5, 32 seeds | PCA 0.002→0.264, RBF 0.024→0.496 | PART (synthetic) |
| SFS-018 | research/sfs-018-neural-weight-subspace | Neural weight subspace, 30 seeds | Balanced accuracy 0.5 (chance) | NEG |
| SFS-019 | research/sfs-019-blind-primitive-transfer | Independent source/target primitive instances, 32 seeds | Shift 0: PCA 0.0019 vs RBF 0.053; 29/32 seed wins | POS (synthetic only) |
| SFS-020 | research/sfs-020-heldout-operator-composition | Held-out multi-step operator compositions | Depth 2: PCA 0.016 vs RBF 0.239; 31/32 seed wins | POS (synthetic only) |
| SFS-021 | research/sfs-021-neural-weight-functional-transfer (+ corrected) | Weight averaging / meta-predicted weights vs output ensemble | Weight mean 2.50, meta-prediction 3.06, output ensemble 1.07–1.13 | NEG for weight space; consistent with exp 52 |
| SFS-022 | research/sfs-022-independent-function-families | Disjoint function families | PCA 0.0009 vs RBF 0.0031, polynomial 0.0027 | POS (synthetic only) |
| SFS-023 | research/sfs-023-random-heldout-compositions | Random held-out compositions, depth 2–5 | PCA 0.026–0.062 vs RBF 0.25–0.28 | POS (synthetic only) |
| SFS-025 | research/sfs-025-source-basis-ablation | Learned vs random/shuffled basis, 48 seeds | Learned 0.0005 vs random 1.35, shuffled 1.40, RBF 0.009 | POS control: the learned basis carries the signal |

Rows carried over from SFS-002…014 branches:

| ID | Location | What | Result | Verdict |
|---|---|---|---|---|
| SFS-002 | research/sfs-002-function-subspace-discovery | Data-driven function-subspace discovery | See branch report | PART / exploratory; no automatic neural-network construction or weight synthesis shown. |
| SFS-003 | research/sfs-003-nonlinear-composition-stress | Nonlinear held-out composition stress test | See branch report | PART / exploratory; no automatic neural-network construction or weight synthesis shown. |
| SFS-004 | research/sfs-004-support-budget-scaling | Target-support budget scaling | See branch report | PART / exploratory; no automatic neural-network construction or weight synthesis shown. |
| SFS-005 | research/sfs-005-blind-mixture-recovery | Blind mixture recovery; 8 paired seeds; PCA vs random basis, polynomial ridge and RBF | Median PCA NMSE 0.01485; 8/8 vs random, polynomial and RBF | PART — same latent source/target family; PCA only, not blind atom discovery. |
| SFS-006 | research/sfs-006-max-operator-generalisation | Max-operator generalisation; 8 paired seeds; PCA vs random basis, polynomial ridge and RBF | Median PCA NMSE 0.80179; 7/8 vs random, 4/8 vs polynomial, 2/8 vs RBF | PART — same latent source/target family; PCA only, not blind atom discovery. |
| SFS-007 | research/sfs-007-product-composition | Product composition; 8 paired seeds; PCA vs random basis, polynomial ridge and RBF | Median PCA NMSE 1.33615; 8/8 vs random, 5/8 vs polynomial, 4/8 vs RBF | PART — same latent source/target family; PCA only, not blind atom discovery. |
| SFS-008 | research/sfs-008-noisy-nonlinear-transfer | Noisy nonlinear transfer; 8 paired seeds; PCA vs random basis, polynomial ridge and RBF | Median PCA NMSE 0.13906; 8/8 vs random, 7/8 vs polynomial and RBF | PART — same latent source/target family; PCA only, not blind atom discovery. |
| SFS-009 | research/sfs-009-absolute-difference-ood | Absolute-difference OOD; 8 seeds; PCA vs random basis, polynomial ridge and RBF | PCA median NMSE 5.90539; beats RBF in only 1/8 seeds; polynomial and RBF outperform it in most trials. | PART — source and target share latent functions; no blind atom discovery. |
| SFS-010 | research/sfs-010-nested-composition-depth | Nested composition depth; 8 seeds; PCA vs random basis, polynomial ridge and RBF | PCA median NMSE 0.34512; beats random and polynomial in 8/8, RBF in 5/8. | PART — source and target share latent functions; no blind atom discovery. |
| SFS-011 | research/sfs-011-threshold-operator-ood | Threshold-operator OOD; 8 seeds; PCA vs random basis, polynomial ridge and RBF | PCA median NMSE 1.51231; beats random 7/8 but polynomial and RBF only 1/8 each. | PART — source and target share latent functions; no blind atom discovery. |
| SFS-012 | research/sfs-012-division-operator-ood | Division-like operator; 8 seeds; PCA vs random basis, polynomial ridge and RBF | PCA median NMSE 0.21570; beats random 8/8, polynomial 6/8 and RBF 6/8. | PART — source and target share latent functions; no blind atom discovery. |
| SFS-013 | research/sfs-013-disjoint-function-family | Disjoint source/target primitive families; 16 paired seeds; PCA against unrelated/random basis and standard regressors | Median PCA NMSE 0.30648; polynomial 0.15367; RBF 0.13554; random basis 1.24631. | PART — synthetic function-space transfer only; no neural-network construction. |
| SFS-014 | research/sfs-014-source-relevance-control | Source relevance control; 16 paired seeds; PCA against unrelated/random basis and standard regressors | Median relevant-source PCA NMSE 0.00103 vs unrelated-source PCA 0.36035. Random 1.23024; polynomial 0.54863; RBF 0.31862. | PART — synthetic function-space transfer only; no neural-network construction. |
