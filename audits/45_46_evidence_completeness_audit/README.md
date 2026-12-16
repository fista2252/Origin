# Experiments 45–46 evidence-completeness audit

**Date:** 2026-12-16  
**Reviewed source:** `research/codex-handoff-45-46`, directory `experiments/45_46_circuit_analysis`.  
**Scope:** independent repository-artifact and protocol review. No model training, target scoring, private data access, or binary archive reconstruction.

## What was inspected

The frozen protocol, report, source (`circuit.py`, `run.py`), focused tests, replay script, reproduction instructions, and SHA256 manifest were read from GitHub. The code implements the stated exact shallow-ReLU Gaussian Gram formula and the CNN unrolling maps each 8×8 convolution activation to its corresponding 3×3 receptive-field row, then folds 2×2 average pooling into the readout with a factor of 1/4. The source-level mapping is consistent with the stated architecture. This is a static mathematical/source review, not an executed numerical reproduction.

## Findings

1. **The repository does not contain the claimed raw run bundle.** The inspected directory contains the protocol, source, tests, replay script and freeze manifest, but no `rows_{seed}.csv`, `checks_{seed}.json`, `export_*.npz`, or `probe_*.npz`. The reproduction note says these are in a companion ZIP supplied in chat. Consequently an independent reviewer cloning this branch alone cannot verify the 144 rows, recompute the table, or run cold replay. This is an evidence-packaging gap, not proof that the reported measurements are wrong.
2. **The published gate is narrower than a general compression claim.** It asks Gaussian pursuit to beat magnitude-refit and sampled-noise methods at width 32 on two architectures. It does not require beating random-refit, exact greedy selection on the empirical training-input Gram, or a conventional data-free distillation baseline. The README correctly reports a failed CNN quality-retention gate and correctly avoids calling the CNN result compression.
3. **The methods are not all in the same information regime.** Gaussian pursuit is analytic and weight-only under an isotropic Gaussian input assumption. Noise pursuit uses synthetic probe inputs. Real calibration uses 256 unlabeled training images and is privileged input-distribution adaptation. It must not be described as strict H1 or as equivalent to the weight-only arm.
4. **The analytic metric is distribution-specific.** The exact arc-cosine/ReLU Gram is mathematically appropriate for zero-mean isotropic Gaussian inputs, but digits are not drawn from that distribution. Its Gaussian-relative error is therefore a proxy objective; held-out digit logits and accuracy remain the task-relevant metrics.
5. **The report's own negative result should stand.** At width 32, MLP analytic compression retains 96.30% vs 96.77% teacher accuracy and reduces stored scalars from 9,482 to 2,378. CNN analytic compression retains 84.01% vs 95.97% teacher accuracy and uses 2,378 scalars versus the original CNN's 1,024 parameters. The predeclared cross-architecture gate fails. This is function approximation/pruning with readout refitting, not target-weight synthesis.

## Reproducibility status

- Source and focused test files are present.
- The manifest lists five frozen files, but this review did not have a checked-out repository runtime to run `sha256sum -c`, execute the unit tests, or reproduce the 4-seed training run.
- The missing raw CSVs, checks JSON, exports and probes prevent independent numerical reproduction from this repository snapshot.
- No claim is made that the focused tests pass in this session.

Run `python audits/45_46_evidence_completeness_audit/audit.py` from a checkout to verify the freeze manifest and enumerate expected missing evidence artifacts. It is a packaging check only; it does not score models.

## Decision and next discriminating experiment

Do not repeat the Gaussian-pruning pilot on the same digits splits. If this function-approximation line is continued, first publish the exact companion evidence bundle with checksums, then test a **different real dataset and independently trained architecture** against same-width magnitude pruning, random selection/refit, empirical-input greedy kernel selection, and data-free distillation. Freeze the quality-retention and original-model storage gates before scoring. This still does not test H1.

The strict H1 blocker remains unchanged: no lineage-disjoint, licensed, accessible public checkpoint corpus has been established for a matched zero-target-information generator comparison.
