# SANE / MultiZoo zero-shot terminology and protocol-boundary audit

Date: 2026-12-16
Base: main 6a5cb7d60c7142c099a1cedc4b66fbe724558ca9
Scope: literature and public-source protocol review. No model training, archive download, or benchmark scoring.

## Decision

The phrase zero-shot knowledge transfer in SANE / MultiZoo-SANE must not be treated as proof that a generated target checkpoint meets ORIGIN's stricter synthesis-time information boundary.

Prior art is direct and important: MultiZoo-SANE adapts SANE to heterogeneous model zoos and studies generation of unseen model weights. ORIGIN must not claim novelty for heterogeneous weight-space learning or zero-shot weight generation in general.

The public implementation's documented sampling workflow includes an anchor image dataset and model sampling / candidate evaluation. ORIGIN strict H1 forbids target-instance probes, target-specific candidate selection, target calibration, target-head fitting, and updates. A result using such information belongs in a separate target-conditioned/adaptation arm, even if no gradient fine-tuning epochs are run.

## Evidence reviewed

1. Falk, Schürholt & Borth, The Impact of Model Zoo Size and Composition on Weight Space Learning, ICLR Workshop 2025, arXiv:2504.10141. Its abstract explicitly studies heterogeneous model zoos and generation of unseen model weights for zero-shot knowledge transfer. Code: https://github.com/HSG-AIML/MultiZoo-SANE
2. MultiZoo-SANE repository README. It describes an adaptation of SANE for inhomogeneous zoos; sample data are not the exact paper models. Its sampling example requires an image dataset dump, a model config, preprocessing, and an anchor dataset.
3. Zenodo 13144018, version v1, published 2024-07-31. It lists the CIFAR-10 CNN sample (44.8 MB, MD5 7d210344db91280ee0943dae089188b0) and three much larger ResNet/Tiny-ImageNet samples. The record describes these as rapid pipeline-evaluation samples, not the exact models used in the ICML paper.
4. ORIGIN main docs/ORIGINAL_HYPOTHESES.md: primary weight+metadata track requires complete state synthesis without target examples, target optimizer/model selection, or target inference feedback.
5. ORIGIN research/h1-information-boundary-clarification: canonical H1 matches target-family population exposure between arms but prohibits held-out target-instance information at synthesis.

## Protocol boundary matrix

| Information / operation | ORIGIN strict H1 | SANE/MultiZoo evidence | Treatment |
|---|---|---|---|
| Training on public model checkpoints | Allowed under frozen source split | Core method | Common capability, not novelty |
| Heterogeneous source zoos | Experimental B arm | Core contribution | Direct prior art |
| Architecture/task descriptor | Allowed if predeclared and non-oracular | Architecture/config metadata used | Match descriptor information |
| Held-out target checkpoint as anchor | Forbidden for target instance | Must be checked per exact sampling run | Separate anchor-conditioned arm |
| Target images/probe batches | Forbidden during strict synthesis | Public sampling workflow uses anchor image dataset | Separate target-probe arm unless proven unused for evaluated draw |
| Candidate ranking on target validation/test | Forbidden | Exact run path must be inspected | Prohibit in strict arm |
| BatchNorm recalibration on target images | Forbidden | Exact sampling implementation must be traced | Adaptation/calibration arm |
| Gradient fine-tuning | Forbidden | Zero epochs rules out only that operation | Report separately |
| Complete generated state and finite executable output | Required | Verify per candidate | Mandatory |

Important restraint: the repository README establishes that an anchor-dataset sampling workflow exists; it does not by itself prove every paper result uses target labels, target test data, or target-specific selection. The exact paper checkpoint, config, and data flow must be traced before making that stronger allegation.

## What is and is not established

- Established: heterogeneous WSL and zero-shot generation of unseen model weights are prior art.
- Established: MultiZoo-SANE's public sampling workflow has an image-anchor dependency in the documented example.
- Not established: whether all published paper metrics depend on target-instance images, validation ranking, or BatchNorm recalibration; exact paper-run tracing is required.
- Not established: that SANE/MultiZoo and ORIGIN strict H1 are identical.
- Not established: any ORIGIN performance advantage.

## Required baseline reproduction before H1 claims

1. Pin exact MultiZoo-SANE commit, config, model-zoo version, and sampling command.
2. Trace every read of target checkpoint files, image batches, labels, validation/test metrics, and BatchNorm buffers from data loader through generated state.
3. Run the published workflow as-authored, preserving all target-conditioned behavior.
4. Add a strict ablation removing target-instance anchors, images, candidate ranking, recalibration, and post-generation updates. Do not silently call the ablation the published baseline.
5. Compare homogeneous SANE, heterogeneous MultiZoo-SANE, ORIGIN A/B/C, nearest retrieval, symmetry-aligned interpolation/model soup, and PCA/ridge on identical held-out lineages and task conditions.
6. Report unconditional draws and all failures; freeze generated states before evaluator access.

## Next discriminating action

The immediate next step is a source-level call-graph trace of the exact MultiZoo-SANE sampling entry point and its data dependencies, then a CPU-only loader smoke test if the 44.8 MB sample can be retrieved and hash-verified. Do not start generator training until corpus lineage/license/schema gates pass.

## Blockers

No dataset bytes were downloaded in this audit. The 44.8 MB archive checksum remains unverified. No SANE source checkout or local experiment runtime was mounted, so no call-graph execution, tests, or training were performed. This is a literature/protocol audit, not a negative model result.

## Sources

- https://arxiv.org/abs/2504.10141
- https://github.com/HSG-AIML/MultiZoo-SANE
- https://zenodo.org/records/13144018
- ORIGIN main docs/ORIGINAL_HYPOTHESES.md
- ORIGIN research/h1-information-boundary-clarification/audits/H1_INFORMATION_BOUNDARY_PROTOCOL.md