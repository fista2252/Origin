# Public model-zoo sample: readiness and leakage audit

Date: 2026-12-16. Scope: source/metadata audit only. No dataset was downloaded, no model was trained, and no accuracy result is claimed.

## Frozen question
Can the 44.8 MB CIFAR-10 CNN sample from Zenodo record 13144018 support a lineage-disjoint, strict zero-update H1 comparison?

## Evidence inspected
- Zenodo record 13144018 lists `cifar10_cnn_sample_ep21-25.zip`, 44.8 MB, MD5 `7d210344db91280ee0943dae089188b0`. It describes these as small datasets for rapid pipeline evaluation of the ICML 2024 SANE work, not the exact models used in the paper.
- The SANE paper describes small CIFAR-10 CNN zoos as LeNet-style networks with 3 convolutional and 2 dense layers, approximately 12k parameters; reported full-zoos split 70/15/15. This is a paper-level description, not proof that the sample has independent lineages or the same architecture/metadata.
- The MultiZoo-SANE repository explicitly says its sample is not the exact paper models and results will differ. Its example pipeline requires preprocessing; pretraining code and sampling evaluation include dependencies beyond a simple CPU metadata inspection.
- Main's original hypotheses require held-out target tasks/lineages, no target anchors/data/refinement for strict synthesis, and retrieval/interpolation baselines. Main's V1 checklist separately demands three distinct task families and matched lifecycle accounting.

## Critical distinction
A 44.8 MB sample is a useful pipeline smoke-test candidate, not automatically a valid confirmatory H1 benchmark. Epoch snapshots 21–25 from the same training run are correlated checkpoints, not five independent source lineages. Treating them as independent models would inflate effective sample size and leak trajectory information. The record title alone does not establish how many independently initialized/trained models are represented.

## Readiness verdict
**Conditionally suitable for loader / serialization smoke tests; not yet certified for H1 scoring.** Before scoring, inspect archive manifest and per-model metadata: model ID, architecture/config hash, training run/seed, dataset, epoch, optimizer/checkpoint provenance, and whether each file is a distinct run or a snapshot. Group all snapshots from one run into one lineage split. If lineage IDs cannot be recovered, the sample cannot support a lineage-disjoint confirmatory claim.

## Frozen next experiment (not run in this audit)
1. Download only the 44.8 MB public sample; verify MD5 before extraction.
2. Inventory archive members and metadata without loading untrusted pickle payloads. If PyTorch serialization is used, use weights-only loading where supported; never execute repository-provided remote code.
3. Count independent run IDs, architectures, seeds, and epochs. Publish a hashed manifest.
4. Require at least 5 independent source lineages and 3 held-out target lineages for a pilot; split by run ID, never by epoch file.
5. Compare nearest-checkpoint retrieval, aligned mean/interpolation, PCA/ridge, homogeneous SANE/MultiZoo reference, and heterogeneous variant only if compatible metadata permits. Strict synthesis is evaluated without target examples, target checkpoints, gradients, or post-generation fitting. Keep adaptation/distillation as separate labeled arms.
6. Freeze seeds, data eligibility, metric, and pass criterion before revealing held-out scores. If lineage count is insufficient, stop confirmatory scoring and use the sample only for loader/replay smoke tests.

## Sources
- Zenodo sample record: https://zenodo.org/records/13144018
- Sample repository and caveat: https://github.com/HSG-AIML/MultiZoo-SANE
- SANE paper: https://arxiv.org/abs/2406.09997
- Original model-zoo dataset docs: https://github.com/ModelZoos/ModelZooDataset
- ORIGIN main protocols: docs/ORIGINAL_HYPOTHESES.md, docs/V1_CHECKLIST.md, docs/JOURNEY.md

## Limitations
This run did not verify the archive's internal manifest or checksum because the download/API route was unavailable in the execution environment. No model results, lineage counts, or reproducibility claims are fabricated.
