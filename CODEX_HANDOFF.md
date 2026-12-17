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


## 16 December 2026 — independent corpus-gate validator audit

- Audited the predecessor `audits/cifar_sample_lineage_provenance_audit/validate_manifest.py` and its manifest/tests. Found fail-open eligibility gaps: free-text license substring plus one lineage-available flag did not require verified architecture schema, explicit lineage IDs, minimum 5 source / 3 target lineages, disjointness, or a checksum actually computed from present archive bytes. Missing archive was only a warning. `read_bytes()` also allocates the entire archive, and archive filename joining lacked basename containment checks.
- Added `audits/strict_h1_corpus_gate_audit/` with frozen protocol, standard-library validator and six tests. The corrected gate requires explicit provenance booleans, 5 unique source IDs, 3 unique target IDs, no overlap, safe basename, valid MD5, and (when archive_dir is provided) an existing archive whose digest is streamed in 1 MiB blocks.
- CPU result: 6/6 unit tests passed; isolated execution 0.017 s. This is a software gate test only. No CIFAR archive was downloaded, no checkpoint was deserialized, and no model score was produced.
- Decision: sample remains NOT H1-eligible. This audit corrects a fail-open software gate; it does not prove the candidate dataset passes provenance requirements or establish H1.
- Next: obtain the 44.8 MB public archive, verify its bytes against MD5 `7d210344db91280ee0943dae089188b0`, inspect only safe metadata, and map independent training lineages. Reject as confirmatory H1 data if 5 source + 3 disjoint held-out target lineages cannot be demonstrated.
- New branch: `research/strict-h1-corpus-gate-audit`, based on `research/cifar-sample-lineage-provenance-audit`. Main remains `6a5cb7d60c7142c099a1cedc4b66fbe724558ca9`; no main write, merge, force-push, paid compute or external spending.


## 17 December 2026 — active-library mismatch confidence audit

- New branch: `research/active-library-mismatch-audit`, based on the strict-H1 corpus-gate research line. Report: `audits/active_library_mismatch_audit/REPORT.md`.
- Audited the published 96-trial active task-specification pilot's committed README, code, and aggregate summary. This is target-query active identification/adaptation, explicitly outside strict H1/H2.
- At 16 answers, out-of-library XOR mean posterior vs held-out accuracy was 0.849836 vs 0.473796 (clean answers; gap +0.376040), and 0.749050 vs 0.476725 (10% answer noise; gap +0.272325). In-library adaptive accuracy was 1.000000 clean and 0.982829 noisy.
- At 16 answers, out-of-library adaptive accuracy was below passive ridge, fixed-design and passive-query baselines in both noise conditions. This is a descriptive aggregate audit, not a calibration curve or significance test.
- Decision: posterior normalized over a misspecified candidate library is not a calibrated probability of correctness. Do not tune a rejection threshold on these same trials. A future mismatch detector needs independent validation task families and must report coverage, accepted-task error and in-library false rejects; abstentions do not count as successful construction.
- Limitations: inspected published aggregate `summary.json`; raw per-trial stdout/predictions were not available in the inspected path. The pilot was not rerun. No new model score or public-benchmark result was produced. No strict H1/H2 claim changes.
- Primary next step remains obtaining the public checkpoint archive and passing the fail-closed corpus gate before strict H1/H2 scoring. No paid compute, private samples, checkpoint deserialization, or main-branch writes.
