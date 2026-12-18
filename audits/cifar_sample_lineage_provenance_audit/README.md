# CIFAR model-zoo sample: lineage and provenance readiness audit

Date: 2026-12-16. Scope: bounded public-source audit and manifest validator. No checkpoint archive was downloaded, no model was loaded, and no performance score was produced. This is a data-readiness audit, not a negative H1 experiment.

## Decision

The public CIFAR-10 CNN sample is a plausible low-storage entry point (published archive size 44.8 MB), but it is **not yet confirmatory H1-ready**. Its filename explicitly identifies five epoch snapshots, ep21-25. Those snapshots must be treated as repeated states of a training run unless per-model provenance demonstrates otherwise; they are not five independent source lineages. The public metadata inspected here does not establish model count, run IDs, parent/seed mapping, architecture tensor schema, or record-level license terms sufficiently to freeze a lineage-disjoint split.

The sample is therefore a candidate for safe archive inspection only after the bytes and metadata can be obtained. Do not start generator training or score a random checkpoint split.

## Sources inspected

1. Model Zoo Dataset repository README: https://github.com/ModelZoos/ModelZooDataset
   - Describes 50,360 unique models across 27 zoos and says epoch-level performance metrics are available.
   - Lists raw and preprocessed zoo archives.
   - States the dataset license as CC-BY 4.0. This repository-level statement is not a substitute for checking the exact Zenodo record and any third-party scope.
2. SANE sample download script: https://github.com/HSG-AIML/SANE/blob/main/data/download_cifar10_cnn_sample.sh
   - Confirms the exact Zenodo URL for cifar10_cnn_sample_ep21-25.zip.
   - Script performs curl and unzip but does not verify a checksum or emit lineage metadata.
3. Zenodo sample record: https://zenodo.org/records/13144018
   - Reports the 44.8 MB archive and MD5 7d210344db91280ee0943dae089188b0.
   - Record describes small samples for rapid pipeline evaluation, not the complete model zoo.
4. CIFAR-10 ResNet-18 record: https://zenodo.org/records/6974029
   - 164.9 GB archive, 1,000 models, epoch snapshots 1/10/50, MD5 bb98d0ac70857014bb6b2b47e5602bf6.
5. CIFAR-100 ResNet-18 record: https://zenodo.org/records/6977382
   - 41.7 GB archive, 1,000 models, epoch 60, MD5 fe65a18b4184159616d7c86b39865bba.

## What is and is not established

- Established: public records and upstream code advertise a 44.8 MB CIFAR-10 CNN sample; upstream dataset project describes CC-BY 4.0; the sample filename spans five epochs.
- Not established: exact number of independent training runs; whether all epochs are present for each run; seed/hyperparameter identity; exact record-level licensing; architecture implementation and complete tensor schema; train/validation/test provenance.
- Not established: any H1 performance, generator quality, or independent replication.

The larger ResNet archives are unsuitable for this bounded free-compute/storage session (164.9 GB and 41.7 GB). The 44.8 MB sample archive download was attempted through the available execution route but could not be retrieved. Its published MD5 is recorded, not verified against bytes.

## Strict H1 eligibility gate

A candidate corpus is eligible only after all are true:
1. Archive retrieved and checksum verified.
2. Exact data/model license and permitted redistribution/use confirmed.
3. Every checkpoint mapped to a stable training-run lineage; epoch snapshots grouped within the same lineage.
4. Architecture implementation and ordered tensor schema verified without executing untrusted remote code.
5. Enough independent lineages exist for source and held-out target splits; split is by lineage, not checkpoint row or epoch.
6. Dataset/task condition and model ancestry are recorded, with no target checkpoint or target-example leakage.
7. Source counts, tensor exposure, generator updates and compute can be matched across homogeneous/heterogeneous conditions.

Until then, do not call the dataset H1-ready.

## Reproducibility artifacts

- candidate_manifest.json: machine-readable candidate metadata and explicit blockers.
- validate_manifest.py: standard-library-only schema, checksum-format, local archive MD5 and eligibility checks.
- test_validate_manifest.py: tests that epoch snapshots trigger a warning, ineligible lineage cannot be promoted, and malformed MD5 is rejected.

CPU tests executed: 3/3 passed. Manifest validation: 0 errors, 2 epoch-snapshot warnings. No model training/scoring.

## Next discriminating action

If the 44.8 MB archive becomes accessible, download it to a bounded temporary directory, verify MD5 before extraction, list archive members without deserializing objects, then inspect only safe metadata/config/JSON/CSV files. Use a non-executing tensor inspection path; do not call pickle-based torch.load on untrusted artifacts. Build a mapping from model ID to seed/run/parent and epochs. If the sample does not contain enough independent lineages, move to a better licensed small zoo rather than counting snapshots as independent.

For H1 scoring after the gate: lineage-disjoint source/target split; homogeneous vs heterogeneous generator at matched target-family exposure and compute; nearest-checkpoint retrieval; valid aligned interpolation/model soup only when common initialization is documented; PCA/ridge; random and target-trained reference controls. No target anchors, target examples, test-guided selection, recalibration, pruning, distillation or gradients in strict synthesis.

## Integrity and resource record

- Base: main 6a5cb7d60c7142c099a1cedc4b66fbe724558ca9.
- New branch created from that exact main commit.
- No main write, merge, force-push, paid job, or external spending.
- No private data, secrets, or untrusted model code accessed.
