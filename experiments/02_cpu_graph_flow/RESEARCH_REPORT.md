# ORIGIN v0–v0.2: falsification-first experimental report

**Date:** 10 December 2026 | **Status:** exploratory synthetic pilot; no support for positive transfer | **Concept:** Project author

## Executive summary
Three experiments were completed on CPU PyTorch. The original aligned flat-vector flow, an alignment-free permutation-equivariant graph flow with a learned first-layer dictionary, and an isolated dictionary-data ablation all failed to demonstrate useful cross-task weight transfer. The graph flow reduced diverse-arm test NMSE from 2.031816 to 1.292423 (36.4% relative reduction), but the diverse arm still lost to target-only, shuffled and untrained auxiliary controls. In the dictionary-only ablation, trained auxiliary weights did not improve on target-only or shuffled weights. The strongest matched single-network baseline, nearest-checkpoint retrieval, achieved 0.060664 NMSE. No spending is justified by these results. This is not a proof that all weight-space generation or transfer is impossible.

## Scientific assessment
The original proposal (included separately) seeks conditional generation W ~ p(W | architecture, task metadata), using learned source weights rather than original examples in the generator objective. A task descriptor does not generally identify a desired function: if two tasks share identical descriptors but require different outputs, a generator cannot reliably select the right one without additional information. Weights can transfer information already encoded in the zoo; there is no general guarantee of recovering missing knowledge. Permutation symmetry is only one issue: ReLU positive rescalings and many functionally equivalent parameterizations also exist. A hidden unit's first-layer incoming vector can be interpreted relative to fixed input coordinates; deeper units cannot be interpreted independently of preceding units, activation, and outgoing connections. Graph equivariance means v(Pw,c,t)=P v(w,c,t), not invariant ordered output. It supports permutation-consistent generation but does not guarantee functional accuracy, novel computation, or extrapolation. A 1,633-parameter model contains far less information than a frontier LLM and these pilots cannot establish scale behavior.

## Prior work and novelty
- Ha et al., HyperNetworks (2016): https://arxiv.org/abs/1609.09106 — weight-producing networks long predate ORIGIN.
- Schürholt et al., SANE (ICML 2024): https://proceedings.mlr.press/v235/schurholt24a.html — scalable weight representations and sequential generation.
- Falk et al., Model Zoo Size and Composition (2025): https://arxiv.org/abs/2504.10141 — heterogeneous zoo composition and zero-shot knowledge transfer; substantial overlap with H1.
- Permutation Equivariant Neural Functionals (NeurIPS 2023): https://papers.neurips.cc/paper_files/paper/2023/hash/4e9d8aeeab6120c3c83ccf95d4c211d3-Abstract-Conference.html — symmetry-aware weight processing.
- Graph Metanetworks for Processing Diverse Neural Architectures: https://research.nvidia.com/labs/toronto-ai/GMN/ — graph-based weight processing over architectures.
- Geometric Flow Models over Neural Network Weights (2025): https://arxiv.org/abs/2504.03710 — generative models incorporating weight symmetries.
- NNiT (ICML 2026): https://proceedings.mlr.press/v306/kim26ay.html — width-agnostic generation with structural alignment.
- Permutation-Equivariant Flow Matching for Alignment-Free Neural Weight Generation (September 26 2026): https://arxiv.org/abs/2609.32833 — especially close to our graph flow, so the general alignment-free approach is not novel.
- Learning Model Representations Using Publicly Available Model Hubs: https://arxiv.org/abs/2510.02096; Universal Hypernetworks for Arbitrary Models: https://arxiv.org/abs/2604.02215; A Night at the LLM Zoo: https://arxiv.org/abs/2611.07103 — cited in original proposal and earlier literature discussion; exact claims should be verified from primary papers before publication.
This is a targeted literature scan, not an exhaustive review. Candidate contribution is a controlled causal test of reusable cross-task unit/edge representations, not the invention of weight generation, permutation-equivariant generation or heterogeneous zoos. No novelty claim is established.

## Protocol and data
See PROTOCOL.md for the original pre-run plan. Target architecture 16–32–32–1 ReLU MLP (1,633 weights/biases). Target tasks are mixtures of two functions with scalar descriptor a. Train a=0,.2,.4,.6,.8,1; validation .1,.7; test .3,.5,.9. 48 independent target checkpoints, 16 auxiliary checkpoints from three other synthetic regression tasks, 20 independent conventional references (8 validation, 12 test). Source models trained with independent initialization and data streams (1,024 samples, 60 epochs, Adam .004). Generator sees weights and family/task descriptor, no task samples. Evaluation uses 2,048 independent inputs per condition; no test-model optimization. All models share architecture and input coordinate system; this is cross-task, NOT real cross-modality or architecture transfer. Source quality gate passes (test reference mean 0.027639 <= 0.25). Two generator seeds 101,202; 10 draws per condition; 60 test draws per generator arm across seeds; these are not 60 independent generator or zoo replicates. Validation-selected baseline is nearest checkpoint. H1 original threshold B at least 10% lower than A2 and C. H2 requires <=.25 NMSE and at least 10% better than selected baseline. Both fail. The graph and dictionary experiments were designed after observing pilot results, using the same fixed zoo and test tasks; they are exploratory, not independent confirmations.

## Experiment 1: aligned flat flow
325,153 parameters, 600 updates, batch 16, 24 Euler integration steps. Hungarian alignment to train-only reference; per-tensor normalization from target zoo. Five arms: A1 target exposure matched with masked auxiliary slots, A2 target replay (same update count/batch), B trained auxiliary, C per-tensor shuffled auxiliary (marginals retained, relations broken), R untrained initial auxiliary. A1 and A2 bracket differing effective exposures. All arms use shared target draws/time/noise by seed. Baseline selection uses validation only. Test NMSE below (lower better; 1 = constant test-mean reference, an evaluation reference not a deployable baseline).

| Method | Mean test NMSE |
|---|---:|
| Conventional trained reference | .027639 |
| Nearest checkpoint | .060664 |
| Nearest + noise (selected zero scale) | .060664 |
| Ridge weight regression | .527577 |
| Aligned condition-mean interpolation | .539611 |
| PCA residual sampling | .541185 |
| Random initialization | 1.219605 |
| A1 | 1.642959 |
| A2 | 1.799851 |
| B | 2.031816 |
| C | 1.507216 |
| R | 1.549716 |

Every generated test network had finite values. B was 12.9% worse than A2 and 34.8% worse than C. There is no evidence of H1/H2 support. CPU measured program elapsed 14.23s, process wall time 17.34s, maximum RSS 374,656 KiB (~366 MiB). A longer-duration flat flow sensitivity run was interrupted after 7/10 arms; only logged completed runs/checkpoints are preserved in sensitivity/. First seed B=1.6651, A2=1.7588, C=1.6326, R=1.7224, A1=1.6582. The second seed only A1/A2 completed; no aggregate claim from the partial run.

## Experiment 2: dictionary-conditioned equivariant graph flow
Implementation in set_origin.py. First-layer unit u=(incoming weights,bias), 17 dimensions. Shared 17→32→12→32→17 autoencoder trained for 150 updates on each arm, frozen in flow training. The encoder code is an additional feature, not a hard latent bottleneck. Second-layer nodes use permutation-invariant incoming edge statistics, bias and outgoing scalar weights. Shared message passing along the actual inter-layer edge matrix and global means supplies relational context. Separate shared node readouts and bilinear edge readout output the velocity of every weight and bias. Hidden-node positions are not embedded. Training uses raw unaligned weights; alignment only for diagnostics. Same seed, batch, target task descriptors, 600 flow updates and generation schedule. GraphFlow total 35,383 parameters (includes frozen dictionary). Not compute/parameter-matched to flat flow; dictionary training is extra. Shuffled controls preserve raw rather than aligned per-tensor marginals (same multisets, different order). This is NOT a sequential set decoder, learned discrete dictionary, width-generalization experiment, or graph transformer. All ten software tests passed, including numerical permutation equivariance and valid generated weight shape. This verifies code behavior, not learning quality.

| Arm | Flat NMSE | Graph NMSE | Graph seed 101 | Graph seed 202 |
|---|---:|---:|---:|---:|
| A1 | 1.642959 | 1.136912 | 1.126926 | 1.146897 |
| A2 | 1.799851 | 1.104169 | 1.125951 | 1.082388 |
| B | 2.031816 | 1.292423 | 1.333344 | 1.251502 |
| C | 1.507216 | 1.116958 | 1.134227 | 1.099690 |
| R | 1.549716 | 1.199028 | 1.236011 | 1.162044 |

B worse than A2 by 17.1%, C by 15.7%, R by 7.8%; same ordering on both seeds. All graph arm means are worse than constant evaluation reference. A2 and C beat random initialization but B does not. Graph improved B relative to original flat, but this cannot be causally attributed to symmetry, dictionary, capacity or extra updates individually. First graph command was interrupted after 8/10 runs, remaining two finished with --resume. Combined set_run.log records all ten. summary.json timing only describes resumed invocation; not total runtime. The resumed invocation peak RSS was 366,748 KiB (~358 MiB), not a measurement of complete graph run peak. Graph source distance metrics are stored in set_results/metrics.csv. Mean for B: nearest aligned RMS 1.0864 normalized weight units, residual outside aligned target-source affine span 0.8338, nearest functional NMSE 1.0814. Nontrivial distance is not evidence of useful novelty: random or broken networks are distant too. Diagnostics compare to target zoo, not every source lineage or all equivalences; no claim of non-memorization.

## Experiment 3: isolate dictionary training population
All graph generators now train on the same A2 target-only checkpoints, with exactly matched generator initial seeds/draws and frozen dictionaries. Only dictionary pretraining population varies. Each dictionary gets 150 updates, same batch size, graph flow gets 600 updates. Code dictionary_ablation.py. Two seeds; all four arms completed. A2 control exactly reproduces graph A2. Same benchmark reused, no fresh confirmatory test.

| Dictionary | Mean test NMSE | Seed 101 | Seed 202 |
|---|---:|---:|---:|
| Target only | 1.104169 | 1.125951 | 1.082388 |
| Target + trained aux | 1.105207 | 1.120844 | 1.089569 |
| Target + shuffled aux | 1.092227 | 1.115577 | 1.068876 |
| Target + random aux | 1.109496 | 1.137732 | 1.081261 |

Trained auxiliary dictionary ~0.094% worse than target-only and ~1.19% worse than shuffled. This is a null-like descriptive result, not evidence of equivalence or statistically reliable inferiority. One important limitation: the graph can bypass the learned dictionary using raw input features. It may not use learned codes at all. This ablation tests this particular feature augmentation, not the proposed hard-bottleneck generative vocabulary.

## Important threats to validity
Small 64-source zoo (84 with independent references), two generator seeds, one zoo seed/configuration, task metadata simplistic, shared architecture, no real multimodality. Auxiliary functions may not share useful primitives with target, so negative transfer is unsurprising; H1 is conditional on task relatedness. Models from the same architecture have differing learned functions; more data need not help. Alignment approximates permutations only. Weight reconstruction/flow losses do not directly reward functional quality. No full functional-loss training (would violate strict weight-only objective). No uncertainty intervals meaningful at population scale. Nearest-checkpoint baseline is especially strong because target tasks are interpolations between nearby train descriptors; it is legitimate but not an extrapolation benchmark. No baseline full reproduction of SANE/GMN papers. No hard bottleneck, no set matching, no variable widths or architecture generation, no validation-based capacity sweep. Compute match across arms is approximate (same shapes/updates; A1 loss masks half), not across generator architectures. No target test updates, no paid compute, no hardware test on consumer PC.

## Proposed next experiment (not run)
Test a deliberately constructed compositional setting in which auxiliary checkpoints learn reusable primitives, such as distinct sinusoidal and product functions, and target checkpoints learn unseen mixtures. Match target exposure, independent auxiliary count and budget across related trained, unrelated trained, shuffled and random controls. Hold out complete primitive combinations and independently resample zoo seeds, not just nearby mixture coefficients. Include retrieval, output ensembles (clearly report increased parameter count), aligned interpolation, dictionary-only no-graph baseline, no-dictionary graph, frozen-random code, hard-bottleneck set decoder, and a parameter/compute-matched flat flow. First establish reconstruction fidelity and functional viability on held-out trained weights; only then test generation. Use first-layer features in fixed coordinates; for deeper units define relational codes and decode edges relative to preceding unit sets. A stochastic unordered set generator must break symmetry through exchangeable noise; no positional embeddings alone are not sufficient for consistent cross-layer assembly. Train on checkpoint loss only; optionally create separate, explicitly labeled functional-loss track with probe examples. Freeze hyperparameters on new validation groups, evaluate fresh test groups with at least five independent zoo seeds and generator seeds, paired comparisons at zoo level. Keep original H1 threshold of >=10% relative improvement over A2 and C, also compare R, and H2 threshold <=.25 NMSE plus >=10% improvement over strongest validation-selected baseline. Require meaningful performance plus novelty diagnostics, not just weight distance. Pre-register before running. If controlled known-shared-primitives benchmark fails, stop scaling and investigate reconstruction/conditioning rather than spend on hardware.

## Hardware and reproducibility
Actual runtime Linux CPU-only PyTorch 2.10.0+cpu, Python 3.13.5, NumPy 2.3.5, SciPy 1.17.0. A consumer i7-6700K, 16 GB RAM and GTX 1660 Ti 6 GB should comfortably run this size on CPU; GPU unnecessary. This is an inference from measured CPU memory and model size, not a benchmark of that PC. Use compatible CUDA PyTorch build from https://pytorch.org/get-started/locally/ only if needed; check torch.cuda.is_available() and device support before running. Use FP32, small batches and 2 CPU threads initially. CUDA results need not exactly match CPU seeds. Avoid cloud rental until new local preregistered results beat controls and retrieval. No investment made. See README.md for commands and bundled evidence.


**Archive note:** Any mentioned generated checkpoints, binary arrays or execution logs are outputs of the historical scripts and are not included. Regenerate as necessary using the source code.
