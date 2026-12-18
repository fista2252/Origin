# H1 confirmatory protocol contract (pre-scoring template)

Status: FROZEN DESIGN TEMPLATE; not yet executable because no eligible corpus is verified. Date: 2026-12-16.

## Units and split
- Unit of independent provenance: original training run / parent lineage, not checkpoint file or epoch.
- Minimum: 5 source lineages and 3 held-out target lineages; source and target lineage IDs disjoint.
- Hold out target task conditions as well as lineages.
- Every checkpoint, epoch, fine-tune, EMA copy or derived checkpoint sharing a parent remains in one partition.
- Require public, compatible license, checksum-verified bytes, trusted architecture schema and complete state contract.

## Arms
A. Target-family-only population.
B. Same target-family population plus heterogeneous auxiliary populations.
C. Same target-family population plus architecture-matched random/untrained or structure-destroyed auxiliaries.
D. Optional extra target-family-only lineages to distinguish auxiliary diversity from additional sample count.

A/B/C must share exact target-family lineage IDs and target checkpoint exposure. Match model/generator capacity, optimizer, number of optimizer steps, batch schedule, sampler, validation budget and measured FLOPs as closely as possible. Log actual target and auxiliary examples/tensors/tokens and FLOPs. If exact FLOP matching requires masked slots or target replay, report both A1 (target exposure fixed; auxiliary slots masked) and A2 (fixed update budget; auxiliary slots replaced by target replay); neither alone substitutes for B-vs-C.

## Synthesis-time allowlist
Allowed: frozen generator, fixed deterministic decoding, target architecture schema, predeclared task descriptor.
Forbidden: target-instance checkpoint/anchor, target examples or labels, target probe responses, target validation/test scores, target-specific search, recalibration, fitted heads, optimizer steps, pruning, teacher logits/features, or any post-generation update.

Freeze and hash the complete generated state (including required buffers) before evaluator access to held-out target queries. No best-of-N selection using target performance; report all unconditional draws.

## Baselines
- Nearest source checkpoint selected using descriptor only.
- Valid symmetry-aligned interpolation/model soup under training-only alignment.
- Conditional PCA / low-rank Gaussian or ridge generation fit only on permitted source population.
- Standard architecture-specific random initialization.
- Independently trained target reference, reported as a quality reference and cost ceiling, not a zero-update baseline.

## Seeds, metrics and gates
- Minimum 5 independent generator seeds; publish all generated samples.
- At least 3 held-out target lineages and at least 2 independently defined target task families for a confirmatory generalization claim.
- Primary metric: per-target held-out NMSE (lower is better); report raw MSE and target variance as well.
- Primary contrast: B versus A and B versus C, paired on identical held-out targets.
- Practical H1 threshold: at least 10% lower mean NMSE than both A and C, with paired uncertainty supporting improvement; report uncertainty separately over target lineages and generator seeds.
- H2: B must also beat the strongest descriptor-eligible retrieval/interpolation/PCA-ridge baseline by at least 10% on held-out conditions and pass functional novelty checks. A novel but inaccurate model does not pass.
- All generated models must load and produce finite outputs. Any failure counts; no post-hoc filtering.
- Stop if B fails either A or C on the primary criterion. Do not tune on test results; archive negative result and propose a distinct hypothesis.

## Required raw evidence
Archive per-lineage metadata, licenses, hashes, parent graph, source split, task split, generator config/checkpoint hashes, seeds, exact commands/environment, all predictions and per-task metrics, complete generated state hashes, nearest-source/interpolant distances after valid symmetry handling, functional comparisons, wall-clock and FLOP accounting, peak RAM/VRAM, and excluded rows with reasons.

## Current execution status
No eligible corpus has passed the archive/license/schema/lineage gate. This file freezes the comparison contract only. It does not authorize scoring on the CIFAR sample or any unverified dataset. No scores are reported.
