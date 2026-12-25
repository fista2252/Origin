# ORIGIN — consolidated research log

Snapshot: 25 December 2026. Status: **PAUSED**.

This is a high-level record of research wings, experiment outcomes and stopping decisions. It is not a substitute for the [registry](EXPERIMENT_REGISTRY.md), [journey](JOURNEY.md), [raw experiments](../experiments/README.md) or [canonical handoff](../CODEX_HANDOFF.md). Results are benchmark-specific and must not be pooled. No new experiments were run for this log.

## Overall outcome

ORIGIN investigated whether previously learned computation can be reused to construct new models more cheaply than full training. Reusing trained donor outputs with a small fitted head worked in several low-label settings, including real image tasks. This is not the same as generating weights with zero target information.

The strongest frozen-library replacement claim failed: exp 59 fine-tuned and averaged the same three selected models, achieving 0.840 balanced accuracy versus 0.804 for the frozen library at equal inference cost (not equal training cost). Whether the library selects better models than a fixed trio remains untested. Strict H1 remains unsupported, not disproven.

## Wings and halt reasons

| Wing | Outcome | Decision |
|---|---|---|
| Weight generation / H1 | Homogeneous sources beat heterogeneous ones in strict tests; narrow zero-shot synthesis barely beats interpolation. | Parked: needs licensed, lineage-disjoint checkpoint corpus and matched controls. |
| Donor compiler / function composition | Trained donors help with few target labels; five-bank replication passed in synthetic grammar. Dense output combination is strong on real data. | Small-scale track closed; no claim of zero-target synthesis. |
| Frozen model library / routing | Beats scratch and some single-model baselines; fine-tuned selected ensemble wins at equal inference cost. | Replacement claim closed; selection benefit untested. |
| Weight merging / cross-architecture | Output ensembles outperform weight merging; bridges fail gates. | Closed for tested methods. |
| Function substrate / atoms (H2) | Scalar algebra and some synthetic subspaces work; scratch-network atom/codebook tests fail. | Atom/codebook track closed; broader H2 open. |
| Checkpoints and trajectories | Some identities work, but direct statistics are cheaper; nonlinear recovery/forecasting weak. | Closed on accuracy or cost. |
| Pruning | Empirical input covariance helps digit MLPs; weight-covariance heuristic fails. | Parked; narrow result, not H1. |
| Vision, motion, language | Constrained composition works; simple baselines or supplied structure limit claims. | Historical, narrow. |
| CSV generator | Standalone CPU export works, but not best on real datasets. | Usable artifact, not proof of H1. |
| Infrastructure | Cloud runtime DNS blocked corpus downloads; owner's PC accessed Hugging Face. | Runtime-specific blocker, not a failed model experiment. |

## Why the project halted

- Owner paused work on 25 December after exp 59. Do not start new experiments without resumption.
- Exp 59 overturns the strongest interpretation of exp 58; fixed-trio selection control remains unrun.
- Exps 60–61 failed atom/codebook gates; do not repeat scratch-network searches as-is.
- Small-CNN scaling saturates at low label budgets; relevant donors matter more than diversity.
- Strict H1 needs a licensed, lineage-disjoint corpus and safe access. Cloud DNS blocked downloads; owner's PC has accessed Hugging Face.
- Exp 41 failed the 10x lifecycle cost gate. Smaller payload is not equivalent to total savings.
- Exp 45–46 raw ZIP is missing from the repo; exp 09 bootstrap intervals remain unverified. Use A8 exact sign-flip instead of repeating audits.

## Experiment outcomes

POS = passed stated gate, not universal success; NEG = failed; PART = mixed or narrow; BLOCKED = not run; AUDIT = no new model evidence. IDs and branches follow the registry. Some SFS runs are on research branches.

| ID | Experiment, result and status |
|---|---|
| 09 | main — Donor compiler: compose frozen donors with a fitted head, 32/64 target labels — 96/96 pair and triple trials < 0.05 NMSE; matched random/unrelated banks 0/96; saturating links 5/32. One synthetic domain, one donor bank. — POS (restricted) |
| 11 | solver-independent-pilot — Nonlinear head selection over 3 independent donor populations — Saturating tasks 24/24 (was 3/24); pair/triple unchanged; trained banks beat random/unrelated. — POS (synthetic grammar only) |
| 12 | fast-solver — Batched algebraic head fitting — 5.07x faster median head fit, same 94/96 passes. Not a lifecycle saving. No noise-robustness gain. — POS (speed only) |
| 13 | checkpoint-transport — Weight-only checkpoint transport on real digits, homogeneous vs heterogeneous auxiliaries — H1 fails: homogeneous 94.01% beats heterogeneous 93.25%; known inverse warp 96.97%; target-trained 99.82%. — NEG |
| 14 | learned-neuron-span — Learned-neuron residual transport under occlusion/blur — Coverage selection does not beat unchanged anchor meaningfully (90.25% vs 89.02%); scratch 99.16%. — NEG |
| 15 | checkpoint-tomography — Recover ridge sufficient statistics from multiple checkpoints — Exact with diagonal-penalty checkpoints (54/54); full Gram fails on diabetes (rank 32). Direct statistics are cheaper. — PART (math identity) |
| 19 | queue-19-42 — Statistics vs checkpoints — Storing statistics directly is smaller and faster. — NEG |
| 20 | queue-19-42 — Optimal probe budget, 10x compression — Smallest payload 19–40% of dense; no 10x. — NEG |
| 21 | queue-19-42 — Stochastic objective recovery — Numerically works; loses on cost to direct covariance. — NEG (cost) |
| 22 | queue-19-42 — Quantization and metadata recovery — fp16 fine; int8 fails 1% threshold; unknown LR non-identifiable. — PART |
| 23 | queue-19-42 — Independent learned representation transfer — Learned ridge 87.24% vs raw RBF 96.53%. — NEG |
| 24 | queue-19-42 — Capability transplant digits 0–4 to 5–9 — Learned probe 87.24% vs scratch 95.42%. — NEG |
| 25 | queue-19-42 — Function-preserving width expansion — Exact, but random expansion equally good. — PART |
| 26 | queue-19-42 — Symmetry-aware weights / matching — Weight matching 99.02% (established method, not new). — PART |
| 27 | queue-19-42 — **Strict zero-anchor conditional generator (H1 pilot)** — Heterogeneous 0.7322 vs homogeneous 0.6513 mean NMSE; heterogeneous worse on 37/54 episodes and every family. — NEG |
| 28 | queue-19-42 — Useful diversity (coverage selection) — Loses to nearest on product family. — NEG |
| 29 | queue-19-42 — Donor trajectory alignment — Does not beat hold. — NEG |
| 30 | queue-19-42 — Learned optimizer in function space (proxy) — Gate failed. — NEG |
| 31 | queue-19-42 — Training-process identification — LR/objective scaling non-identifiable (proof). — PART |
| 32 | queue-19-42 — Nonlinear local secant — Median HVP relative error 0.77; not accurate. — NEG |
| 33 | queue-19-42 — Controlled deep feature composition — Zero-shot 50% (chance); learned ridge below random/RBF. — NEG |
| 37 | queue-19-42 — Nonlinear head sufficient statistics — Local Taylor only; test loss worse than masked. — NEG |
| 38 | queue-19-42 — Unseen-task information audit — Proof: same source evidence admits opposite unseen semantics. — PART (theory) |
| 39 | queue-19-42 — Construction grammar out-of-grammar — Sparse 0.3350 vs tuned RBF 0.2643. — NEG |
| 40 | queue-19-42 — Parameter-scale audit — Blocked by failed upstream gates. — BLOCKED |
| 41 | queue-19-42 — Complete lifecycle accounting — Payload 12–43x smaller, wall time not 10x faster. — NEG (cost) |
| 42 | queue-19-42 — Independent final replication — Needs external evaluator and 3 successful families. — BLOCKED |
| 43 | cross-architecture-43-44 — Affine bridge / paired-response head transfer CNN↔MLP — Fails gate; affine ridge stitching is exactly ridge logit distillation. — NEG |
| 44 | cross-architecture-43-44 — Synthetic data-free probes with recipient coverage — Fails gate. — NEG |
| AT | active-task-specification — Active query identification over a 112-classifier library — In-library: 100% at 8 answers. Out-of-library XOR: about 85% confidence at about 47% accuracy, worse than passive baselines. — PART |
| WC | weight-covariance-pilot — Teacher-weight covariance prior for pruning — Gate failed: digits MLP passes; CNN 8.7% (needs 10%); cancer 4% worse. Do not tune this heuristic again. — NEG |
| BC | breast-cancer-distribution-aware-pruning — Empirical vs analytic-Gaussian calibration pruning, breast cancer — Mixed: better at 16 units, marginally worse at 32. 3 seeds. — PART |
| DP | digits-source-covariance-pruning — Source-input empirical Gram pruning on digits MLP — 49–54% lower teacher-logit NMSE vs isotropic, 5/5 seeds. — POS (pruning, not H1) |
| DT | digits-covariance-architecture-transfer — Precommitted second architecture/split replication of DP — Directional replication passed at 12 units (3/3), 2/3 at 24 units. Same dataset, n=3. — POS (modest) |
| SFS-001 | research/sfs-001-shared-function-substrate — One hand-authored typed primitive vocabulary composed into addition and image-rotation graphs on bundled public scikit-learn digits — Addition 100/100 exact; rotation RMSE 1.6605439865e-16 over 5,391 image-angle cases; both graphs <=4 nodes; ablations fail closed. Expressivity only; no discovery or neural-network reconstruction. — POS (expressivity only) |
| 47 | Five-bank replication of exp 09 — **POS** — Trained compiler beats random and unrelated donors, and every baseline, in 5/5 independent banks at 32 and 64 labels. The gate was frozen in commit `ba06ac0`. |
| 48 | Strict H1, digits model zoo — **POS (narrow)** — Zero-shot hypernetwork AUC 0.974 vs retrieval 0.896 and interpolation 0.963, 5/5 seeds. The edge over interpolation is small (56/100 targets), and a linear ridge map nearly matches it. Heterogeneous vs homogeneous: PARTIAL 4/5, confounded by coverage. |
| 49 | Exp 09 compiler on real digits — **NEG** (gate) — Probability-output donors blow up under standardisation (median NMSE up to 4355). A post-hoc clipped-logit variant wins all 60 contrasts but is not pre-registered. Rerun it with a frozen gate. |
| 50 | Distractor donors — **POS** (loose gate) — With 36 distractors at 64 labels, exact-group recovery is still 46–47/48 and NMSE is unchanged. At 32 labels, pair recovery drops (19→11–15 of 24); that drop was not gated. |
| 51 | Donor-quality curve — **POS** — Donors at probe NMSE 0.04–0.07 still give a compiler NMSE of 0.11–0.16 vs a support MLP's 0.71–0.79 (3/3 seeds). The advantage is lost at probe NMSE ~0.3. |
| 52 | Weight-space merging — **NEG** — Zero-shot task arithmetic is 176–275× worse than function-space composition, and support-fit merges lose to single-donor retrieval. |
| 53 | All-donor dense baselines + off-grammar targets — **POS** (in-grammar) — Sparse selection beats ridge, lasso and elastic net on all donor outputs, and ridge on donor hidden features, in 5/5 banks: 0.007 vs best dense 0.140 at n=32 and 0.006 vs 0.068 at n=64. The win is partly built in (the targets use the compiler's own grammar). Off-grammar: small wins on ratio, compose and link; loses on max3 and sin_sum; clearly loses on unrelated targets, where ridge on donor hidden features wins. |
| 54 | Exp 49 rerun, logit fix frozen — **PARTIAL** — On fresh seeds it beats the random and unrelated banks and all pixel baselines, 60/60. It does NOT beat dense ridge over the same 12 real donors (14/20 medians ≤ 0). It wins only on multiplicative (gated) targets, 20/20. On real data most of the gain comes from the donors, not from sparse selection. |
| 55 | Real CNN zoo on CIFAR-10 (16 donors, 2 held-out classes) — **POS** — The frozen zoo beats a scratch CNN and pixel logistic at 32 and 128 labels: 6/6 in-library cells and 6/6 cells with novel held-out classes. Controls pass 12/12. Dense logistic over all donor logits is the best combiner (8/12 cells); sparse compiler 1/12; fine-tuning 0/12. Margin over scratch: +0.06–0.10 AUC at n=32, +0.02–0.05 at n=128. Caveats: scratch and fine-tune are untuned; the unrelated control is weak; only 5 novel tasks per seed. Data is CIFAR-10 from the Hugging Face `uoft-cs/cifar10` mirror. Running cuDNN BatchNorm with cuDNN off gives a 8–10× speedup on a GTX 1660 Ti. |
| XF1 | research/cross-family-transfer-2026-12-19 — Source-selected 16-atom transfer across six synthetic semantic families; 10 variants/family; full dictionary and modest MLP controls — Transfer reached GREEN on 7/60 cases; full hand-designed dictionary 42/60; MLP 0/60. Transfer had 480 source + 192 target observations vs 192 target observations for other methods, yet usually lost. No primitive discovery or weight synthesis. — NEG (transfer robustness) |
| ENV1 | research/runtime-blocker-ledger-2026-12-19 — Runtime DNS reachability check for the public checkpoint-corpus preflight — Python 3.13.5 CPU runtime available (3 CPUs, ~4.97 GB free RAM), but DNS resolution failed for both github.com and huggingface.co. GitHub connector reads worked; local runtime cannot clone/download the required public corpus. No model experiment executed. — BLOCKED |
| 56 | experiments/56_donor_scaling — CIFAR-10 donor library 16 vs 32 vs 64, 3 seeds, exp-55 tasks — Dense combiner AUC at 32 labels: known classes 0.964→0.970→0.970, unseen 0.894→0.902→0.900. Random-donor control keeps rising (0.704→0.724→0.735 unseen). Sparse 3-donor compiler falls with size (unseen 0.861→0.841→0.836). — PART — library still beats scratch (+0.09–0.12); same-dataset library saturates at ~32 donors. d16 ran before the donor-uniqueness fix (829a29d); d32 used the protocol-fix run; d64 ran on Kaggle (2× T4). |
| 57 | experiments/57_ceiling_diversity — Ceiling + diversity: CIFAR-10 libraries 16/32/64 at 32–2048 labels; mixed libraries with CIFAR-100/SVHN donors; 4 seeds (Kaggle) — Unseen classes, dense: same64 − same16 = +0.019 (n=32) … +0.013 (n=2048), error −28% at 2048. mix32 ≤ same32 everywhere; mix64 ≈ same64. Scratch catches dense at 2048 labels (.969 vs .967); feat_probe .978. — PART — more donors help when labels allow (label bottleneck, not data); off-domain diversity at equal count does not help; relevance matters. One CNN architecture only. |
| 58 | experiments/58_library_vs_foundation — 24 frozen public timm models (CNN, ViT, MAE, BEiTv2, EVA02, CLIP, SigLIP, DINOv2) on 6 targets (DTD, EuroSAT, RESISC45, GTSRB, Pets, HAM10000), 5/10/25 shots, 3 draws (Kaggle) — top3_cv_concat beats best of select_cv / DINOv2-B linear / DINOv2-B fine-tune on 5/6 datasets (+1.1 to +2.3 balanced-accuracy points; loses GTSRB −1.5). Paired: 45/54 episodes vs fine-tune, 47/54 vs oracle single model. stack_all 3/6. Edge over fine-tune: +6.8 pts at 5-shot, −0.5 at 25-shot. — POS — gate passed (pre-registered ≥4/6); small margins; ~3× inference params; fine-tune baseline is DINOv2, not the selected model. **Superseded by exp 59: the win over fine-tuning does not hold.** |
| 59 | experiments/59_equal_compute — Exp 58 library vs fine-tuning the same models it selects, single and 3-model ensemble (equal inference cost); same 54 episodes, 162 fine-tune jobs (Kaggle) — Integrity 162/162. Mean balanced accuracy: ft_top3_ensemble .840, library .804, ft_selected .804, DINOv2 fine-tune .778. G1 FAIL: library beats the ensemble on 1/6 datasets. G2 PASS: beats ft_selected on 5/6. G3 FAIL: 6/18 episodes at 5-shot. — NEG — frozen reuse does not replace fine-tuning. Whether the library's *selection* helps is untested (no fixed-trio control). |
| 60 | experiments/60_sfs_atoms — SFS atom suite: 1-D functions, PCA / dictionary / neuron / atom-algebra atoms from 180 sources vs RBF, polynomial, scratch MLP and multitask fine-tuning; in-family, held-out families, compositions; 24 seeds (Kaggle) — All 7 gates fail: held-out families 1/24, composition 4/24, beats fine-tuning 0/24. Learned atoms are worse than random atoms out of family (.53 vs .32 NMSE); a 20→540 source library does not help. Review: unequal tuning weakens G2 (vs equally tuned rbf_src, neuron atoms tie). — NEG — atoms are an in-family prior only |
| 61 | experiments/61_neuron_codebook — K1: shared neuron codebook across 50 aligned MLPs (Fashion-MNIST, CIFAR-10, 3 populations each), spherical k-means on unit incoming vectors, vs per-model codebooks and a shared weight subspace at equal bits (Kaggle) — No shared vocabulary in deep layers: a single network already needs all 256 codes, K grows ~linearly with the number of networks (exponent 0.86–0.90), 256 shared codes lose 28–53 pts, unseen networks lose 29–32 pts. Shared subspace needs full rank in deep layers. G1/G2/G3 0/6 on both datasets. — NEG — SFS closed as a substrate claim |
| SFS-015 | research/sfs-015-automatic-dictionary-discovery — Automatic dictionary discovery, 30 seeds — Median NMSE: PCA 0.129, RBF 0.179, NMF 0.219, dictionary 0.263, polynomial 0.354, random 1.43 — PART (synthetic) |
| SFS-016 | research/sfs-016-source-target-distance — Transfer vs source/target overlap, 32 seeds — No clean monotone trend; RBF often best — PART (synthetic) |
| SFS-017 | research/sfs-017-unseen-composition-depth — Composition depth 1–5, 32 seeds — PCA 0.002→0.264, RBF 0.024→0.496 — PART (synthetic) |
| SFS-018 | research/sfs-018-neural-weight-subspace — Neural weight subspace, 30 seeds — Balanced accuracy 0.5 (chance) — NEG |
| SFS-019 | research/sfs-019-blind-primitive-transfer — Independent source/target primitive instances, 32 seeds — Shift 0: PCA 0.0019 vs RBF 0.053; 29/32 seed wins — POS (synthetic only) |
| SFS-020 | research/sfs-020-heldout-operator-composition — Held-out multi-step operator compositions — Depth 2: PCA 0.016 vs RBF 0.239; 31/32 seed wins — POS (synthetic only) |
| SFS-021 | research/sfs-021-neural-weight-functional-transfer (+ corrected) — Weight averaging / meta-predicted weights vs output ensemble — Weight mean 2.50, meta-prediction 3.06, output ensemble 1.07–1.13 — NEG for weight space; consistent with exp 52 |
| SFS-022 | research/sfs-022-independent-function-families — Disjoint function families — PCA 0.0009 vs RBF 0.0031, polynomial 0.0027 — POS (synthetic only) |
| SFS-023 | research/sfs-023-random-heldout-compositions — Random held-out compositions, depth 2–5 — PCA 0.026–0.062 vs RBF 0.25–0.28 — POS (synthetic only) |
| SFS-025 | research/sfs-025-source-basis-ablation — Learned vs random/shuffled basis, 48 seeds — Learned 0.0005 vs random 1.35, shuffled 1.40, RBF 0.009 — POS control: the learned basis carries the signal |
| SFS-005 | research/sfs-005-blind-mixture-recovery — Blind mixture recovery; 8 paired seeds; PCA vs random basis, polynomial ridge and RBF — Median PCA NMSE 0.01485; 8/8 vs random, polynomial and RBF — PART — same latent source/target family; PCA only, not blind atom discovery. |
| SFS-006 | research/sfs-006-max-operator-generalisation — Max-operator generalisation; 8 paired seeds; PCA vs random basis, polynomial ridge and RBF — Median PCA NMSE 0.80179; 7/8 vs random, 4/8 vs polynomial, 2/8 vs RBF — PART — same latent source/target family; PCA only, not blind atom discovery. |
| SFS-007 | research/sfs-007-product-composition — Product composition; 8 paired seeds; PCA vs random basis, polynomial ridge and RBF — Median PCA NMSE 1.33615; 8/8 vs random, 5/8 vs polynomial, 4/8 vs RBF — PART — same latent source/target family; PCA only, not blind atom discovery. |
| SFS-008 | research/sfs-008-noisy-nonlinear-transfer — Noisy nonlinear transfer; 8 paired seeds; PCA vs random basis, polynomial ridge and RBF — Median PCA NMSE 0.13906; 8/8 vs random, 7/8 vs polynomial and RBF — PART — same latent source/target family; PCA only, not blind atom discovery. |
| SFS-009 | research/sfs-009-absolute-difference-ood — Absolute-difference OOD; 8 seeds; PCA vs random basis, polynomial ridge and RBF — PCA median NMSE 5.90539; beats RBF in only 1/8 seeds; polynomial and RBF outperform it in most trials. — PART — source and target share latent functions; no blind atom discovery. |
| SFS-010 | research/sfs-010-nested-composition-depth — Nested composition depth; 8 seeds; PCA vs random basis, polynomial ridge and RBF — PCA median NMSE 0.34512; beats random and polynomial in 8/8, RBF in 5/8. — PART — source and target share latent functions; no blind atom discovery. |
| SFS-011 | research/sfs-011-threshold-operator-ood — Threshold-operator OOD; 8 seeds; PCA vs random basis, polynomial ridge and RBF — PCA median NMSE 1.51231; beats random 7/8 but polynomial and RBF only 1/8 each. — PART — source and target share latent functions; no blind atom discovery. |
| SFS-012 | research/sfs-012-division-operator-ood — Division-like operator; 8 seeds; PCA vs random basis, polynomial ridge and RBF — PCA median NMSE 0.21570; beats random 8/8, polynomial 6/8 and RBF 6/8. — PART — source and target share latent functions; no blind atom discovery. |
| SFS-013 | research/sfs-013-disjoint-function-family — Disjoint source/target primitive families; 16 paired seeds; PCA against unrelated/random basis and standard regressors — Median PCA NMSE 0.30648; polynomial 0.15367; RBF 0.13554; random basis 1.24631. — PART — synthetic function-space transfer only; no neural-network construction. |
| SFS-014 | research/sfs-014-source-relevance-control — Source relevance control; 16 paired seeds; PCA against unrelated/random basis and standard regressors — Median relevant-source PCA NMSE 0.00103 vs unrelated-source PCA 0.36035. Random 1.23024; polynomial 0.54863; RBF 0.31862. — PART — synthetic function-space transfer only; no neural-network construction. |

## Additional exploratory SFS runs

SFS-002–004 explored function subspaces, composition stress and support budgets; no neural-network construction established. SFS-005–014: PCA often beat random bases when source and target shared latent structure, but results varied sharply by operator and distribution shift; disjoint families often favored polynomial/RBF. See the [registry](EXPERIMENT_REGISTRY.md) for individual rows. These are not blind atom discovery.

## Audits and preflights

- P1–P5: seed hierarchy, paired controls and corpus eligibility; P4 superseded fail-open P5.
- A1–A14: exp 09 statistics and provenance. A8 exact sign-flip is canonical; bootstrap intervals remain unverified. Exp 09 donors share a generator seed; noise is common-mode per episode.
- A15–A24: H1 boundaries, pruning gates, missing circuit artifacts, active-spec calibration, model-zoo lineage, lifecycle cost and handoff bookkeeping. These are not additional model experiments.
- L1–L6: prior-art and corpus discovery. Public model zoos exist, but strict matched zero-update synthesis remains unproven. Corpus leads and license constraints are in the registry.

## Parked ideas and next decision if resumed

1. Fine-tune a fixed DINOv2/CLIP/SigLIP trio and average on exp 59 episodes; compare with the library-selected trio (0.840). If selection adds no value, close that wing.
2. Mixed-modality library (image, text, audio) and learned routing: untested; compare against strong single-model adaptation and routing baselines at matched total compute.
3. Strict H1: verify licensed, lineage-disjoint corpus with frozen P4 gate before testing homogeneous vs heterogeneous synthesis. No target examples, anchors, updates or target-guided selection.
4. H2: automatic primitive discovery, with random atoms, symbolic/program synthesis baselines, equal source+target budgets and held-out families. Synthetic wins do not prove general neural construction.
5. Self-evolving topology and alternative computational substrates: ideas only; see [backlog](IDEAS_BACKLOG.md).

## Reporting rules

Freeze gates, seeds, controls and budgets before scoring. Preserve raw rows, versions, checksums, resource costs and failed runs. Separate weight-only synthesis from support-labelled composition, fine-tuning, distillation and pruning. Do not repeat closed gates or audits without a specific defect or new discriminating control. Cite prior work; many positive findings confirm known transfer and composition results. No paid compute, unsafe checkpoint deserialization or automatic merges. See [handoff](../CODEX_HANDOFF.md).
