# ORIGIN research handoff — 16 December 2026

Main is immutable at 6a5cb7d60c7142c099a1cedc4b66fbe724558ca9. Do not merge, force-push, change repository settings, or approve a merge. Treat research branches as evidence to verify, not ground truth.

## Current decision

H1 remains unsupported, not disproven. Heterogeneous weight-space learning and zero-shot generation of unseen weights are established prior art (Falk et al., arXiv:2504.10141; Falk et al., arXiv:2510.02096). ORIGIN must not claim those broad ideas as novel.

The narrow unresolved question is whether complete executable target weights can be synthesized under ORIGIN's precise no-target-instance-information boundary, with held-out source lineages and task conditions, beating the closest WSL baseline and strong simple baselines.

## Evidence / decision ledger

- Main original hypotheses: H1 is heterogeneous vs homogeneous source populations at matched target exposure/compute; H2 requires beating retrieval/interpolation/statistical generation on held-out conditions.
- Pilot 27: heterogeneous mean NMSE 0.7322113960 vs homogeneous 0.6512617932; hetero worse 37/54 correlated episodes in one synthetic grammar. Negative for that protocol only.
- Experiment 09: few-shot donor composition with 32/64 target labels and fitted head; adaptation, not strict H1.
- Experiments 45–46 and covariance pilot: function approximation/compression, not H1; covariance pilot failed its gate.
- CIFAR-10 CNN sample: Zenodo lists 44.8 MB and MD5 7d210344db91280ee0943dae089188b0; actual bytes/hash, license scope, schema, and independent lineage mapping remain unverified.
- SANE/MultiZoo: direct prior art for heterogeneous WSL and unseen weight generation. The documented sample workflow uses an anchor image dataset. Whether every published score uses target-instance probes, validation selection, or BN recalibration remains unresolved until exact run-path tracing. See audits/SANE_MULTIZOO_ZERO_SHOT_BOUNDARY_AUDIT.md.

## Taxonomy

- Strict weight-only synthesis: complete state from frozen generator + allowed descriptor; no target-instance anchors/examples/probes/scores/updates.
- Adaptation: target probes, fitted heads, recalibration, target ranking, or gradient updates.
- Pruning: removing/masking existing parameters.
- Distillation: fitting student to teacher outputs/features.
- Retrieval, interpolation/model soup, PCA/ridge: mandatory baselines, not new synthesis claims.

## Next discriminating experiment

1. Pin and trace the exact MultiZoo-SANE sampling entry point/config; identify every target checkpoint/image/label/score read and every state mutation.
2. Reproduce the published workflow as-authored, then create a clearly labeled strict ablation removing target-instance anchors, probes, target ranking, recalibration and updates.
3. Verify the small CIFAR sample's bytes, checksum, license, schema, and run lineage before using it.
4. Require at least five independent source lineages and three disjoint held-out target lineages; hold out task conditions too.
5. Compare homogeneous SANE, heterogeneous MultiZoo-SANE, ORIGIN A/B/C, retrieval, valid symmetry-aligned interpolation/model soup, PCA/ridge, and target-trained reference.
6. Freeze unconditional outputs before held-out evaluation; report all failures and lineage-level uncertainty.

## Resource and integrity

Public data only. No paid jobs, external spending, private samples, secrets, or untrusted code execution. Bound CPU and leave memory headroom. Preserve negative evidence. No main writes, force-pushes, merges, or automatic approvals. Current audit performed no training or scoring because the sample archive and local runtime were unavailable.