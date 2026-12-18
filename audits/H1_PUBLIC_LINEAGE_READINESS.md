# H1 public-lineage readiness and literature audit

Date: 2026-12-15. Research-only desk audit; no model training or new benchmark scoring was performed.

## Decision

Do not launch another synthetic proxy for H1. The repository's own frozen evidence says the pilot-27 heterogeneous mixture loses to homogeneous sources (paired mean NMSE delta +0.0809496; 37/54 paired episodes worse), while the paired episodes share only three seeds and one synthetic grammar. This is evidence against that tested mixture, not a falsification of H1.

The next decisive experiment still requires a legally usable, provenance-audited public checkpoint population with a common target architecture and lineage-disjoint split. The present run did not verify a downloadable, compatible set of such checkpoints or their licenses. Therefore the real-checkpoint H1 experiment remains blocked, not negative.

## Literature checks and implications

1. **Zeng et al., “Generative Modeling of Weights: Generalization or Memorization?” CVPR 2026.** The authors evaluate four representative weight-generation approaches and report substantial memorization/interpolation, with simple perturbation/ensemble baselines competitive. Their reported G.pt data-scaling result suggests data quantity can matter, but does not establish cross-task, cross-architecture transfer. This directly supports mandatory nearest-training-checkpoint and behavior-novelty controls. Links: https://openaccess.thecvf.com/content/CVPR2026/papers/Zeng_Generative_Modeling_of_Weights_Generalization_or_Memorization_CVPR_2026_paper.pdf ; https://boyazeng.github.io/weight_memorization/

2. **MergeBench (NeurIPS 2025 Datasets and Benchmarks).** Its taxonomy separates parameter averaging, task arithmetic, Fisher merging, RegMean, TIES and DARE. These are useful established baselines for merging related fine-tunes, but they are not evidence of unconditional or cross-lineage weight synthesis. Any ORIGIN comparison must state whether sources share a base checkpoint and whether task-vector construction uses a common anchor. Link: https://proceedings.neurips.cc/paper_files/paper/2025/file/91f7f71cb04699f387dc863da42a1fe3-Paper-Datasets_and_Benchmarks_Track.pdf

3. **Systematic study of model merging in LLMs (2025 preprint).** The reported comparison across four open-weight base models, twelve fine-tunes per base and sixteen benchmarks finds Task Arithmetic the only method that reliably improves over base models in that setup; other methods often degrade. This reinforces using a simple Task Arithmetic control when common-base fine-tunes are available, while not confusing this with strict zero-anchor generation. Link: https://arxiv.org/abs/2511.21437

4. **Model Merging by Output-Space Projection (2026 preprint).** This uses calibration inputs and teacher outputs to solve an output-space objective. It is a strong adaptation/merge comparator where calibration is allowed, but is explicitly outside ORIGIN's strict weights+metadata zero-update track. Link: https://arxiv.org/abs/2605.29101

## Experimental taxonomy to enforce

- Strict weight-only synthesis: generator receives source weights/architecture/task metadata only; target inference has no target anchors, examples, gradients, distillation, pruning or recalibration.
- Adaptation: target data, calibration, target checkpoint or gradient updates are used. Report separately.
- Pruning/compression: a known teacher is transformed to a smaller model. This is not target synthesis.
- Distillation: student is optimized against teacher outputs or labels. This is not strict weight-only synthesis.
- Model merging: combines related trained checkpoints, often sharing a common initialization; report separately from generating a novel target checkpoint.

## Frozen next experiment specification (not run)

**Question:** Does adding lineage-disjoint heterogeneous source checkpoints improve zero-update synthesis of held-out target checkpoints beyond matched homogeneous sources and retrieval/interpolation controls?

**Prerequisite:** At least two independently trained source lineages per task family, one common architecture/parameter schema per comparison, explicit public license and provenance, and enough held-out checkpoints to split by lineage rather than random checkpoint rows. No dataset samples or private training data may be used.

**Freeze before training/scoring:**
- Split by source lineage and target task condition; publish IDs and license/provenance.
- Same target-family source count, optimizer updates, tokens/parameter exposure and compute for homogeneous and heterogeneous generators.
- Baselines: nearest source checkpoint; aligned interpolation/model soup only where alignment/common initialization is valid; PCA plus ridge reconstruction; random source selection; target-trained reference as upper bound.
- For common-base fine-tunes only, additionally Task Arithmetic and TIES/DARE as merge baselines; label these merging, not synthesis.
- No target anchors, target examples, test-guided selection, gradients, calibration, pruning or distillation in strict inference.
- Primary metrics: task score, function/logit distance, nearest-source weight and behavioral distance, paired confidence intervals clustered by independent lineage.
- Gate: heterogeneous generator must beat the strongest eligible retrieval/PCA/interpolation baseline on held-out lineages in at least two task families, with paired interval excluding zero, while maintaining target task quality. Otherwise reject this implementation and preserve result.

**Blocker:** This run did not establish a compatible licensed checkpoint corpus or access to its actual weight files. No substitute synthetic data was scored. The next run should first produce a manifest of candidate model IDs, architecture, license, base lineage, tensor schema, download size and availability. If no compatible corpus is available within free storage/compute, report the blocker and do not train.

## Evidence status

- Pilot 27 paired audit: existing evidence, independently re-parsed in prior audit; not repeated here.
- Experiments 45–46 and covariance pilot: pruning/function approximation, not H1.
- New model training/scoring this run: none.
- Main branch: must remain unchanged.
