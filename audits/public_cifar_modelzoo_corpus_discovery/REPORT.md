# Public CIFAR-10 model-zoo corpus discovery

**Date:** 2026-12-18  
**Type:** public-data provenance/readiness audit; no model training or benchmark scoring.

## Decision

The previous blanket statement that strict-H1 work has no usable public pretrained-weight population is now too broad. Two concrete, licensed Hugging Face model-zoo datasets are publicly described and provide independently seeded training trajectories with accessible checkpoint files:

1. `weightspacelabs/eval-zoo-resnet18-cifar10`: 10 ResNet-18 trajectories (seeds 1–10), epochs 0–50, 510 FP32 checkpoints, 122 tensors/checkpoint; CC BY 4.0.
2. `weightspacelabs/eval-zoo-vit-cifar10`: 10 ViT-Small trajectories, 101 checkpoints each (epoch 0–100), 1,010 FP32 checkpoints, 21.3M parameters/checkpoint; MIT license; full population approximately 86 GB.

Both are CIFAR-10 image-classification populations. The ResNet subset is explicitly described as a subset of the Schürholt et al. Model Zoos population. The ViT page documents a common training recipe, 10 different seeds, and a held-out population used for weight-space research. Both dataset pages were updated 16 December 2026 according to Hugging Face repository metadata.

## What is established vs not established

- **Established from public metadata:** repository IDs, task, architectures, checkpoint counts, seed counts, tensor counts (ResNet), parameter count and total size (ViT), and declared dataset licenses.
- **Not independently verified in this run:** actual download of weight bytes, per-file checksums, exact training-run ancestry, whether seed runs are fully independent beyond initialization/randomness, and license compatibility of every upstream dependency/data artifact.
- The two populations share CIFAR-10 and are both image classifiers. This is architecture heterogeneity, not cross-modality or cross-task diversity.
- Ten seeds are ten training runs, not ten unrelated research groups or data lineages. Treat seed as a training-run lineage, and recipe/dataset as shared provenance.
- The ViT archive's 86 GB total is impractical to ingest wholesale in this bounded run. A final-epoch-only subset would be roughly 10 checkpoints × 21.3M FP32 parameters (~0.85 GB raw tensor payload before metadata/compression), but actual downloadable shard sizes and checksums must be confirmed before committing to it.
- The ResNet archive contains 51 checkpoints per run; a final-checkpoint-only subset is likely much smaller than the full 510-checkpoint trajectory, but its exact payload size was not confirmed here.

## Relevance to ORIGIN H1/H2

This corpus makes a small, public, reproducible weight-space pilot plausible. It does **not** itself establish H1.

A defensible first study could hold out complete seed trajectories, use final checkpoints only for the primary population comparison, and compare a ResNet-18 target generator trained with (a) ResNet-only source weights and (b) the same ResNet sources plus matched ViT auxiliary weights. Target-family exposure, number of source checkpoints, generator capacity, training steps, and compute must be matched. The target must be a held-out ResNet training run. At synthesis, no target examples, labels, target checkpoints, anchors, gradient updates, or calibration may be used. Report retrieval, aligned weight matching/interpolation, PCA/ridge or statistical generation, and a conventional target-trained reference.

Important limitation: ViT auxiliary weights cannot simply be concatenated with ResNet tensors and called a heterogeneous generator. A structure-aware shared representation and exact architecture decoders are required. Before training, freeze an explicit representation and test serialization/reconstruction on both architectures. If this requires target-specific fitting, label it accurately and keep the strict zero-update track separate.

The two datasets share CIFAR-10, so the first pilot tests architecture heterogeneity within one task/domain. It does not test cross-modality H1 or unseen-task H2. A second dataset/domain and independently sourced training recipes remain required for broader claims.

## Frozen preflight gates before any scoring

1. Download only public dataset files; use safe tensor/parquet readers and never execute remote model code.
2. Record repository revision, file paths, sizes, SHA-256, license, architecture config, seed/run ID, epoch, optimizer recipe, dataset revision, and upstream source.
3. Verify one final checkpoint from each run loads into a pinned architecture implementation and passes a small public CIFAR-10 validation smoke test. Do not use test labels for model selection.
4. Split by complete training-run seed, never by epoch. Keep all checkpoints from one run in one partition.
5. Primary subset: final epoch only; trajectory experiments are a separate secondary track.
6. Freeze homogeneous vs heterogeneous exposure counts, target lineage split, normalization/serialization, generator capacity, optimizer steps, and compute.
7. Baselines: nearest source checkpoint; symmetry-aware weight matching/interpolation; PCA/statistical generator; random initialization; trained target reference. Distillation or any target-data fit is a separate adaptation track, not H1.
8. Predeclare functional metric, novelty/memorization checks, and a pass criterion before scoring held-out targets.

## Blocker and next action

No checkpoint bytes were downloaded or evaluated in this audit. The next bounded action is a metadata-and-file preflight on the ResNet-18 dataset first: inspect its repository file manifest and sizes, select final checkpoints from all ten seeds, verify hashes and safe loading, and create a lineage manifest. Only after that succeeds should the ViT subset be added. Do not download the full 86 GB ViT archive.

## Sources

- ResNet-18 dataset: https://huggingface.co/datasets/weightspacelabs/eval-zoo-resnet18-cifar10
- ViT dataset: https://huggingface.co/datasets/weightspacelabs/eval-zoo-vit-cifar10
- CIFAR-10 dataset specification: https://www.cs.toronto.edu/~kriz/cifar.html
- Main ORIGIN hypotheses: https://github.com/fista2252/Origin/blob/main/docs/ORIGINAL_HYPOTHESES.md

No paid compute, external spending, private samples, secrets, or remote-code execution were used. Main was not modified.
