# Strict H1 prior-art and discriminating-experiment review

Date: 2026-12-17
Scope: bounded literature and repository review. No training, model scoring, dataset download, or new empirical result.

## Decision

Do not launch another generic checkpoint diffusion/flow pilot. The literature already covers scalable weight-space representations, conditional diffusion over pretrained weights, and evidence that several generators produce near-copies or interpolations.

The remaining defensible ORIGIN question is:

> Under a frozen architecture and target descriptor, does adding lineage-disjoint heterogeneous source checkpoints improve strict zero-update functional synthesis over a homogeneous source population and strong non-generative baselines, at matched source count, target-family exposure, training compute, and storage?

This is original H1. Existing ORIGIN branches have not answered it. H1 remains unsupported, not disproven.

## Prior-art map and implications

### SANE — weight-space representation

Schürholt, Mahoney & Borth, Towards Scalable and Versatile Weight Space Learning, ICML 2024 / PMLR 235.
- Official paper: https://proceedings.mlr.press/v235/schurholt24a.html
- arXiv: https://arxiv.org/abs/2406.09997

SANE represents networks as sequences of weight tokens and learns task-agnostic model representations across larger and varying architectures. Its reported uses include model understanding and useful initialization for new tasks/larger architectures.

Implication: report immediate zero-update performance separately from performance after target optimization. A gain only after gradient updates is initialization/transfer, not H1.

### D2NWG — conditional diffusion over pretrained weights

Soro et al., Diffusion-based Neural Network Weights Generation, ICLR 2025.
- Official proceedings: https://proceedings.iclr.cc/paper_files/paper/2025/hash/f74d79573d71078848973009d0e99bdb-Abstract-Conference.html
- Paper: https://proceedings.iclr.cc/paper_files/paper/2025/file/f74d79573d71078848973009d0e99bdb-Paper-Conference.pdf

D2NWG conditions generated weights on dataset characteristics, task descriptions and architecture specifications, using diverse pretrained models. It reports in-distribution results and initialization/few-shot benefits.

Implication: this is direct prior art, not something ORIGIN can claim to rediscover merely by conditioning diffusion on model metadata. Reproduce the exact information regime; distinguish generated weights evaluated immediately from generated initialization subsequently fine-tuned.

### Generative Modeling of Weights: Generalization or Memorization?

Zeng, Yin, Xu & Liu, CVPR 2026.
- Official paper: https://openaccess.thecvf.com/content/CVPR2026/papers/Zeng_Generative_Modeling_of_Weights_Generalization_or_Memorization_CVPR_2026_paper.pdf
- Project/code: https://boyazeng.github.io/weight_memorization/
- arXiv: https://arxiv.org/abs/2506.07998

The paper evaluates four representative methods and finds generated checkpoints often resemble training checkpoints or simple interpolations. It examines nearest-checkpoint distances, behavior, interpolation, noise and ensemble baselines. It reports that scaling G.pt training data from 2.1M to 20.4M checkpoints improved novelty while maintaining reported accuracy; the benefit was not uniform across methods. It identifies generator overcapacity and underused weight-space structural priors as concerns.

Implications:
- Nearest-source retrieval and interpolation are mandatory baselines.
- Report parameter-space and function-space novelty; raw Euclidean distance alone is insufficient because of permutation/scaling symmetries.
- A generator must beat noise/ensemble controls on a joint quality-and-novelty criterion.
- Dataset size and lineage count differ: thousands of epoch snapshots from a few runs are not thousands of independent lineages.
- This paper constrains tested methods; it does not prove every possible weight generator must memorize.

### Heterogeneous model hubs

Falk et al., Learning Model Representations Using Publicly Available Model Hubs, arXiv:2510.02096 (2025).
- https://arxiv.org/abs/2510.02096

This work studies weight-space representations learned from heterogeneous models collected from public repositories, rather than only curated zoos. Its stated contribution is representation learning and transfer across modalities.

Implication: heterogeneous public-hub representation learning is already prior art. ORIGIN must demonstrate complete zero-update target function synthesis and an advantage over matched homogeneous populations and simple baselines—not merely use a diverse zoo.

## ORIGIN evidence classification

| Result | Correct class | Strict H1? |
|---|---|---|
| Experiment 09 donor compiler | Few-shot donor composition + fitted interaction head | No: target support labels |
| Covariance-prior pilot | Teacher-dependent function approximation / unit selection | No: compresses a known teacher |
| Real-probe covariance comparator | Calibration/adaptation | No: uses 256 target-domain unlabeled inputs |
| Weight-space generator pilots | Weight-only generation attempts | Tested attempts did not beat strong retrieval baselines and/or showed copying/negative transfer |
| Pruning or neuron selection | Compression of an existing teacher | No |
| Distillation | Student fitted to teacher outputs | No |
| SANE/D2NWG followed by optimization | Initialization/transfer | Not strict H1 |

The covariance heuristic's frozen all-configuration gate failed. Its per-seed aggregation audit documents the failure. Do not continue tuning that heuristic on the same proxy task.

The five-bank seed preflight passed seed-stream/truth/input uniqueness checks only; it did not train donors or score targets. It is not the five-bank empirical replication.

## Frozen decisive H1 pilot

### Eligibility gate — before generator training

1. Choose one public, explicitly licensed benchmark collection with downloadable raw state dictionaries and per-run provenance.
2. Verify archive checksum; retain exact bytes or immutable version identifier.
3. Define the independent unit as the underlying training run, not checkpoint file or epoch.
4. Exclude duplicate hashes, resumed/copied runs, shared initialization lineages across train/test, and target-lineage leakage.
5. Require at least five eligible source lineages per source condition and three held-out target lineages per target condition. Pilot minima, not a power guarantee.
6. Verify exact architecture/tensor compatibility, or create a separate architecture-aware track. Never flatten incompatible shapes into one vector.
7. If license, provenance or lineage requirements fail, stop and reject the corpus for confirmatory H1.

### Frozen arms

All strict arms receive the same architecture and permitted task metadata. None receives target weights, examples, logits, gradients, anchors, or evaluation feedback.

A. Homogeneous generator: target-family source population only.
B. Heterogeneous generator: same checkpoint count and optimizer/token/update budget, with auxiliary families replacing rather than simply adding checkpoints.
C. Nearest-source checkpoint retrieval.
D. Alignment-aware interpolation/barycenter where permutation alignment is valid.
E. PCA/ridge/statistical weight reconstruction at matched source exposure.
F. Noise around best eligible source and source-mean/Gaussian sampling.
G. Conventional target-trained reference, privileged upper bound only; excluded from strict H1 arms.

Use paired target tasks and identical evaluation inputs. Report source-preparation compute separately from generator-training compute.

### Strict zero-update boundary

Score each generated model immediately after loading its complete state. No target data, calibration, target-head fitting, batch-normalization recalibration, fine-tuning, pruning, distillation, or gradient update.

Any teacher- or target-example-dependent arm is separately labelled adaptation, calibration, pruning/compression, or distillation. Never aggregate it into H1.

### Outcomes and stop rule

Primary: per-target held-out functional score against a predeclared task-appropriate reference/null. Report each target lineage, not just a pooled mean.

Secondary: nearest-source distance after valid symmetry alignment; functional similarity to nearest source and source ensemble; generated-vs-generated diversity; exact state hash and model size; source/lineage counts; updates, wall time, peak RAM, storage, inference cost; leave-one-source-lineage-out sensitivity.

Pilot success requires heterogeneous to beat homogeneous on the frozen functional criterion in each included target condition, with uncertainty clustered by source and target lineage, without collapsing to retrieval/interpolation/noise controls. Novelty without useful function fails; quality explained by copying/interpolation fails the nontrivial-synthesis claim. If heterogeneous does not improve under matched budgets, archive the negative and stop this implementation rather than tune on test data.

## Bounded work and blocker

No training or benchmark score was produced. GitHub access enabled source/text inspection, but this run did not have a local checked-out repository/runtime or verified raw Model Zoo archive bytes. A new H1 score would therefore be fabricated or violate the archive-lineage gate.

The useful work is the prior-art synthesis and frozen decision protocol. Next empirical action: obtain and verify a suitable licensed archive, or reject it if lineage/shape/license requirements fail. No paid compute, spending, private data, secrets, or untrusted remote-code execution was used.

## Repository evidence reviewed

- main: docs/ORIGINAL_HYPOTHESES.md, docs/JOURNEY.md, docs/V1_CHECKLIST.md, docs/HANDOFF.md
- research/codex-handoff-45-46/CODEX_HANDOFF.md
- research/canonical-pair-audit-protocol/CODEX_HANDOFF.md
- research/covariance-pilot-independent-gate-audit/audits/COVARIANCE_PILOT_INDEPENDENT_GATE_AUDIT.md
- research/covariance-pilot-seed-aggregation-audit/audits/covariance_pilot_seed_aggregation/README.md and implementation
- research/five-bank-seed-preflight/audits/five_bank_seed_preflight/README.md and results.json
- research/weight-covariance-pilot/experiments/weight_covariance_pilot/PROTOCOL.md, run.py, README.md, results.csv
