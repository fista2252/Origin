# H1 prior-art and public-model-zoo readiness audit

Date: 2026-12-16
Scope: bounded literature + artifact-readiness audit; no model training or benchmark scoring was performed.

## Executive decision

**H1 is not a new research question.** Prior work directly studies weight-space learning from heterogeneous populations and zero-shot generation/transfer to unseen model weights. The closest work is Falk et al., *The Impact of Model Zoo Size and Composition on Weight Space Learning* (ICLR 2025 workshop; arXiv:2504.10141), which explicitly introduces heterogeneous model zoos and reports effects of dataset diversity on generation of unseen model weights for zero-shot knowledge transfer. A second close work, Falk et al., *Learning Model Representations Using Publicly Available Model Hubs* (arXiv:2510.02096, 2025), trains a single weight-space backbone on heterogeneous Hugging Face models and reports generation across 30+ architecture/dataset pairs.

Therefore ORIGIN cannot claim novelty for (a) heterogeneous checkpoint populations, (b) weight-space representations over diverse tasks/architectures, or (c) zero-shot generation of unseen model weights in general. A potentially distinct contribution would need a narrower, stricter result: complete executable target weights from source weights plus a task descriptor, with **no target-family checkpoints/anchors, no target examples, no gradient updates or target-head fitting**, held out by both task condition and source lineage, and compared at matched information/compute against retrieval, interpolation, PCA/ridge, and the closest published SANE/MultiZoo baselines. Verify the prior paper's exact zero-shot protocol before asserting even this narrower gap.

## Repository and handoff inspection

Inspected:
- `research/codex-handoff-45-46/CODEX_HANDOFF.md`
- `main/docs/ORIGINAL_HYPOTHESES.md`
- `main/docs/JOURNEY.md`
- `main/docs/V1_CHECKLIST.md`
- recent research branches: h1-public-lineage-readiness, h1-paired-delta-audit, handoff-ledger-refresh, weight-covariance-pilot, active-spec-repro-audit.

Main remains the immutable reference. Prior ORIGIN evidence still indicates that synthetic heterogeneous mixtures often lose to homogeneous/retrieval controls; those negatives do not contradict the published model-zoo results because task populations, architecture, split, and objective differ.

## Prior art and public data evidence

1. **Model Zoos dataset (NeurIPS 2022 Datasets & Benchmarks).** The public ModelZoos/ModelZooDataset repository reports 50,360 unique models across 27 zoos, eight image datasets, and more than 3.8M model states including sparsified twins. It lists raw and preprocessed downloadable zoos for MNIST, Fashion-MNIST, SVHN, USPS, CIFAR-10, STL-10, EuroSAT and ResNet-18 variants. The README states CC-BY 4.0. It also provides code for loading vectorized weights, metadata, and benchmark baselines. This directly resolves the earlier blanket claim that no public lineage-documented model-zoo source exists. It does **not** by itself prove that every checkpoint has complete lineage or satisfies ORIGIN's target/source split; those fields must be audited from the actual metadata.
   - https://github.com/ModelZoos/ModelZooDataset
   - NeurIPS paper: https://proceedings.neurips.cc/paper_files/paper/2022/hash/f94d5edb5c01715d879693ddbfdc1b98-Abstract-Datasets_and_Benchmarks.html

2. **Schürholt et al., Towards Scalable and Versatile Weight Space Learning (ICML 2024).** Zenodo provides rapid-evaluation samples, but listed CIFAR-10 CNN sample is 44.8 MB while CIFAR-10 and CIFAR-100 ResNet-18 samples are each 5.1–5.2 GB. This gives a practical small starting artifact, but sample files are not automatically a valid cross-lineage H1 split.
   - https://zenodo.org/records/13144018

3. **Falk et al., The Impact of Model Zoo Size and Composition on Weight Space Learning (ICLR Workshop 2025; arXiv:2504.10141).** Abstract says the work modifies a common WSL method to accommodate heterogeneous model zoos and studies diversity's impact on generation of unseen weights for zero-shot knowledge transfer; reports significant effects from varying underlying image datasets.
   - https://arxiv.org/abs/2504.10141
   - Project: https://weight-space-learning.github.io/
   - The paper's exact generation protocol, baselines, split unit, and whether any target-specific fitting/conditioning is allowed must be checked from full text/code before comparing it with ORIGIN.

4. **Falk et al., Learning Model Representations Using Publicly Available Model Hubs (2025; arXiv:2510.02096).** Reports a single backbone trained on arbitrary heterogeneous Hugging Face models, with downstream generation for 30+ architecture/dataset pairs including ResNets, ConvNeXts, EfficientNets, ViT, Swin, BEiT and GPT-2. This is even closer to ORIGIN's broad cross-architecture ambition. Its abstract and introduction establish major overlap; this audit does not independently reproduce or validate its reported performance.
   - https://arxiv.org/abs/2510.02096

## Critical distinctions

- **Strict weight-only synthesis (ORIGIN's target claim):** output a complete target parameterization using only permitted source weights and task/architecture descriptor; no target samples, target anchors, target gradients, or target-head fit.
- **Zero-shot transfer/generation:** terminology in prior work must be checked carefully. Some protocols may still use target architecture/dataset descriptors or target-family model examples. Descriptor conditioning is allowed by ORIGIN's proposed formulation; target-specific model weights or labels are not.
- **Adaptation / initialization transfer:** any target gradient steps after initialization; not strict synthesis.
- **Pruning / sparsification:** remove or mask parameters from an existing trained model; not synthesis of a new function.
- **Distillation:** fit a student to teacher outputs/logits, requiring a transfer dataset or generated queries; not weight-only synthesis.
- **Merging:** combine compatible fine-tunes, usually sharing a base; not arbitrary cross-lineage generation.

## Recommended next experiment (not executed here)

A focused reproduction-plus-gap test on the public CIFAR-10 CNN-s Model Zoo, beginning with the small Zenodo sample, only after its manifest and license are verified:

1. Freeze exact artifact DOI/version, file hash, architecture definition, metadata fields, and source/target lineage split before opening test scores.
2. Select a homogeneous training population and a heterogeneous population with the **same number of target-family source models**, same total checkpoint count, parameter budget, and training steps. Hold out entire training seeds/configuration lineages and target task conditions.
3. Generate full target weights without target examples, target checkpoints, gradient updates, or fitted heads.
4. Baselines: nearest checkpoint; aligned linear interpolation; PCA reconstruction/regression; ridge/MLP hypernetwork; published SANE/MultiZoo implementation under its documented protocol; target-trained reference only as an upper bound.
5. Separately report function accuracy, parameter-space distance after permutation alignment, source retrieval similarity, model novelty, wall-clock, peak RAM, and serialized size.
6. A pass requires heterogeneous source weights to beat the best non-generator baseline on held-out lineages with paired uncertainty excluding zero, while preserving target quality. If the chosen public sample lacks the lineage metadata needed for this split, stop and report that precise limitation; do not substitute random checkpoint splits and call them lineage-disjoint.

This is a reproduction/extension of established WSL, not a claim of a new universal architecture. A genuinely distinct ORIGIN claim must beat the closest SANE/MultiZoo method under a stricter no-target-information protocol.

## Compute and execution blocker

No fresh model training, data download, or benchmark score was run in this session. The connected Hugging Face model-search action was unavailable at invocation, and no dedicated local experiment runtime or dataset artifact was mounted in this session. Web evidence was sufficient to correct the prior-art and dataset-readiness assessment. No paid compute or external spending was used.

The 44.8 MB CIFAR-10 CNN sample is the sensible next CPU-feasibility candidate; the 5.1+ GB ResNet samples are not the first choice under the current constraints.

## Sources

- ModelZooDataset README and data links: https://github.com/ModelZoos/ModelZooDataset
- NeurIPS 2022 Model Zoos paper: https://proceedings.neurips.cc/paper_files/paper/2022/hash/f94d5edb5c01715d879693ddbfdc1b98-Abstract-Datasets_and_Benchmarks.html
- SANE sample artifacts: https://zenodo.org/records/13144018
- MultiZoo-SANE / composition study: https://arxiv.org/abs/2504.10141
- Public model hub WSL: https://arxiv.org/abs/2510.02096
