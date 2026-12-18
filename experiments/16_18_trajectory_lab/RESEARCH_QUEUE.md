# ORIGIN research queue — separate review branches only

Updated 2026-12-15. This is a durable research plan, NOT a running compute queue. No new work is merged into main until explicit human review. Before scoring each experiment, freeze protocol, controls, splits/seeds, metrics and stop rule on the research branch if feasible. Record complete lifecycle costs, data/lineage provenance, all failures, tests, and standalone replay. Match source/target exposure and compute. Separate strict zero-anchor synthesis (H1/H2/H4/H6), early-target-history prediction (H5), and adaptation. Never use correlated rows as independent replication. Use public benchmark data and aggregate statistics; do not reconstruct private individual examples. No paid compute without approval. Revisit or skip dependent items if an earlier hypothesis fails.

## Completed

16: ordinary trajectory inversion — failed single-path gate; restarts helped. 17: nonlinear weight forecasts — failed vs hold; corrected numerical preprocessing on fresh seeds after initial instability. 18: active checkpoint probes — passed full-batch quadratic gate; failed stochastic stress and storage advantage unproven.

## Ordered queue (24 proposed experiments)

| ID | Experiment | Comparators and decision gate |
|---|---|---|
| 19 | Statistics vs checkpoints | Direct G/B, compressed sketch, checkpoint archive, retraining. Stop active capture if dominated on bytes/time at matched predictions. |
| 20 | Optimal probe budget | Coordinate, orthogonal, random and adaptive sketches at equal calls. Target 10x fewer bytes than dense statistics at <=1% prediction discrepancy. |
| 21 | Stochastic objective recovery | Repeated averaging, regularized secants, direct covariance. Require median relative discrepancy <=.01 across three datasets without ground-truth batch labels. |
| 22 | Quantization and metadata robustness | fp16/int8, unknown LR/scales, momentum, checkpoint gaps. Quality within 1% at equal acquisition budget; abstain when not identifiable. |
| 23 | Independent learned representation transfer | Independently initialized real MLPs/CNNs, weight matching, CKA/Procrustes, random and fitted random controls. Stop if learned transfer has no advantage. |
| 24 | Capability transplant | Source-disjoint capability; compare scratch, probe, LoRA, fine-tune, stitching and distillation. Require paired gain over strongest conventional control. |
| 25 | Cross-architecture translation | MLP/CNN or different widths, resizing, random, distillation and trained reference. H4: zero-update model beats strongest nontraining baseline. |
| 26 | Symmetry-aware weight tokens | Canonical, aligned, flat and permuted weights; equal capacity/compute. H3: consistent held-out lineage and architecture gains; verify invariance. |
| 27 | Pure checkpoint conditional generator | Ridge/PCA, regression, nearest/interpolation, small hypernetwork. Strict H1/H2: no target anchor/examples/optimization; heterogeneous beats homogeneous and retrieval/interpolation on every family. |
| 28 | Useful diversity vs redundant volume | Fixed source count/compute; similarity, effective rank, coverage, random selectors. Require fresh-task gain vs nearest/random, not just higher rank. |
| 29 | Donor trajectory alignment | Layer scale and permutation alignment; hold, damped, unaligned forecasts. Require improvement in each of three tasks on untouched splits. |
| 30 | Learned optimizer in function space | Weight-only predictor, coordinate optimizer and analytical extrapolation. Hold out datasets/lineages; matched final quality and total source cost. |
| 31 | Training-process identification | Known vs unknown LR/momentum and gaps; inverse equations and simple classifiers. Calibrated uncertainty/abstention. |
| 32 | Nonlinear local secant test | Actual trainable MLP Hessian actions vs autograd HVP, diagonal Fisher and low-rank BFGS. Predict outside fitted directions; no global inversion claims. |
| 33 | Controlled deep feature composition | Visual attributes with combination exposure excluded; kernel/head/fine-tune baselines and donor controls. Require unseen joint attribute improvement. |
| 34 | Real pretrained adapters | Small licensed open-weight models; task arithmetic, TIES, LoraHub-style composition, LoRA, scratch. Require matched data/cost gain beyond reproduction. |
| 35 | Cross-lineage adapter transport | Different bases/architectures; alignment, distillation, identity/random, conventional adapter transfer. Independent reproducible transfer of absent capability. |
| 36 | Multimodal source zoo | Real audio and vision, controlled shared structure, fixed target exposure. Restricted H6: heterogeneous gains on source-disjoint benchmarks. |
| 37 | Nonlinear head sufficient statistics | Logistic/softmax; direct refit, quadratic approximation, Fisher/sketch storage. Test calibration, noise, identifiability; no sample reconstruction. |
| 38 | Unseen-task information audit | Exclude semantics from source data; matched descriptors, shuffled labels, retrieval and oracle. Reject output regrouping/prior target exposure explanations. |
| 39 | Construction grammar audit | Sparse regression, symbolic regression, GP/RBF and frozen-feature controls; tasks outside supplied grammar. Require out-of-grammar gains without simulator access. |
| 40 | Parameter-scale audit | 100k–1M genuinely active parameters, independent donor refits, standalone export. Only scale after baseline gates pass. |
| 41 | Complete lifecycle accounting | Same hardware, quality and deployment workloads; source preparation, fitting, export, inference, validation, storage/memory. V1 >=10x amortized advantage at >=95% matched quality in each domain. |
| 42 | Independent final replication | Blind external rerun on three distinct families with preregistered controls. No V1 or novelty claim before review. |

## Prior-work boundaries

Inverse optimization, Hessian/secant methods and Nyström approximations are established. Weight-history prediction is not novel in itself. Starting points: [training trajectories in prediction space](https://pmc.ncbi.nlm.nih.gov/articles/PMC10962999/), [dynamical stability of neural network training](https://www.frontiersin.org/journals/complex-systems/articles/10.3389/fcpxs.2024.1367957/full), [conditional neural weight updates](https://npg.copernicus.org/articles/33/503/2026/). Before corresponding tests, review hypernetworks, G.pt, dataset distillation, adapter transfer, task arithmetic, TIES and LoraHub literature. This queue is not an originality claim.
