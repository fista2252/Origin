# ORIGIN — current research handoff

Snapshot: 16 December 2026. Main is immutable for this work. Treat branch reports as evidence to verify, not authority. Do not merge or approve anything without explicit user approval.

## Start here
1. Read `docs/ORIGINAL_HYPOTHESES.md`, `docs/JOURNEY.md`, `docs/V1_CHECKLIST.md`, and `docs/HANDOFF.md`.
2. Read the historical handoff at `research/codex-handoff-45-46:CODEX_HANDOFF.md` for the original branch map and decision logic; its 15 December snapshot is historical.
3. Strict H1 is zero-target-information complete-weight synthesis. Keep it separate from adaptation, target-conditioned generation, model merging, pruning/compression, and distillation.
4. Main observed baseline: `6a5cb7d60c7142c099a1cedc4b66fbe724558ca9`. Never write to main, force-push, merge, change repository settings, use paid compute, access secrets, or reconstruct private samples.

## Current evidence and decision ledger
- Experiment 27 paired audit: homogeneous mean NMSE 0.6512617932; heterogeneous 0.7322113960; heterogeneous worse on 37/54 paired episodes. One synthetic grammar and three seeds; negative for this implementation, not broad H1.
- Experiment 09 donor compiler: 96/96 pair/triple trials below 0.05 NMSE in one synthetic domain with 32/64 target labels; 5/32 saturation trials passed. This is few-shot donor composition with target support and a fitted head, not strict H1.
- Experiments 43–46, covariance and solver work: classify by actual information and operation. Adaptation, pruning, analytic function approximation, and distillation are not strict H1.
- Active task specification: target-query active identification; outside strict H1/H2.
- Public checkpoint readiness: `audits/cifar_sample_lineage_provenance_audit/README.md`. The 44.8 MB CIFAR-10 CNN sample is a candidate only. Its five named epochs are snapshots, not independent lineages. Model/run mapping, exact license, tensor schema, and archive checksum remain unverified. Larger ResNet archives are 164.9 GB and 41.7 GB.
- No new H1 model training or scoring occurred in the 16 December lineage-readiness audit. Three manifest tests passed; this is a data-access/provenance blocker, not a negative performance result.

## Next discriminating experiment
Obtain the 44.8 MB CIFAR-10 CNN sample in an environment with working Zenodo access. Verify MD5 `7d210344db91280ee0943dae089188b0` before extraction. Inspect archive members and safe metadata without executing remote code or unpickling unknown checkpoints. Map each model ID to training run, seed, parent, hyperparameters, and epoch snapshots. Verify the exact record license. If at least five independent source lineages and three held-out target lineages cannot be formed, do not use this sample for confirmatory H1.

After corpus gate: freeze lineage-disjoint splits; compare homogeneous vs heterogeneous generators at matched target exposure and compute; include nearest-checkpoint retrieval, valid aligned interpolation/model soup only with common-base evidence, PCA/ridge, random controls, and target-trained reference. Strict synthesis gets no target anchors, target examples, gradients, recalibration, pruning, or distillation. Use lineage-level paired uncertainty. Archive a failed gate and move to a genuinely different hypothesis.

## Resource and integrity rules
Use bounded CPU jobs with memory headroom. No paid jobs or external spending. No private data or secrets. Never execute untrusted repository code or pickle-based checkpoint deserialization. Preserve raw evidence, exact seeds, code/data hashes, exclusions, and protocol before scoring. Main remains unchanged; research branches only; no automatic merge.
