# MultiZoo-SANE zero-shot protocol boundary audit

Date: 2026-12-16  
Scope: source-level reproducibility audit of the public HSG-AIML/MultiZoo-SANE implementation. No dataset download, model training, or benchmark scoring was performed. This is a protocol classification result, not a reproduction of paper metrics.

## Decision

The inspected MultiZoo-SANE repository contains a real weight-space model-generation pipeline, but its included CIFAR-10/100 ResNet-18 sampling configuration is **not equivalent to ORIGIN's strict H1 zero-target-information track**.

The example configuration sets:
- `finetuning_epochs=0`: no downstream optimizer epochs in this evaluation call;
- `anchor_sample_number=5`: five anchor model checkpoints are used to initialize the sampled weight-space embeddings;
- `bootstrap_iterations=1`, `bootstrap_samples=200`, `bootstrap_keep_top_n=10`: generated candidates are filtered by target-task performance;
- `reference_dataset_path`: a target-task image dataset is supplied for candidate selection;
- `bn_condition_iters=50`: generated BatchNorm running statistics are recalculated using image batches.

This distinction matters. Zero gradient fine-tuning is not the same as zero target information. The evaluated pipeline uses target-family anchor weights and target-task examples for conditioning/model selection. It is a strong and relevant **anchor-conditioned generation/adaptation** comparator, but should not be cited as a strict no-anchor/no-example H1 baseline without a separately configured run that disables those paths.

## Source-level evidence (pinned upstream revision)

Audited upstream repository: https://github.com/HSG-AIML/MultiZoo-SANE  
Observed upstream tree commit: `e34cda5b797b7e12a5d8c4dad313818dec8563f4`.

1. `experiments/pretrain_cifar_10_100_res_18.py` configures the bootstrapped evaluation callbacks with `finetuning_epochs=0`, `anchor_sample_number=5`, `bootstrap_iterations=1`, `bootstrap_samples=200`, `bootstrap_keep_top_n=10`, `bn_condition_iters=50`, and task-specific reference datasets.  
   Pinned source: https://github.com/HSG-AIML/MultiZoo-SANE/blob/e34cda5b797b7e12a5d8c4dad313818dec8563f4/experiments/pretrain_cifar_10_100_res_18.py

2. `get_anchor_embeddings()` loads an anchor model dataset with `torch.load`, calls `__get_weights__()`, slices the first `samples` weights, and encodes those weights with the learned autoencoder. Thus the five anchors are actual checkpoint tensors, not merely an architecture descriptor.  
   Pinned source: https://github.com/HSG-AIML/MultiZoo-SANE/blob/e34cda5b797b7e12a5d8c4dad313818dec8563f4/src/mzsane/sampling/get_anchor_embeddings.py

3. `kde_sample_bootstrapped.sample_model_evaluation_bootstrapped()` uses those anchor embeddings to sample candidate checkpoints. It optionally calls `condition_checkpoints()`, then calls `bootstrap_model_evaluation()` to rank candidates on the supplied reference dataset and retain the best candidates.  
   Pinned source: https://github.com/HSG-AIML/MultiZoo-SANE/blob/e34cda5b797b7e12a5d8c4dad313818dec8563f4/src/mzsane/sampling/kde_sample_bootstrapped.py

4. `condition_bn()` loads each generated checkpoint, switches the network to training mode, and runs forward passes under `torch.no_grad()`. BatchNorm running statistics change even though gradients and trainable parameter updates are absent. The code docstring explicitly describes this as tuning BatchNorm statistics.  
   Pinned source: https://github.com/HSG-AIML/MultiZoo-SANE/blob/e34cda5b797b7e12a5d8c4dad313818dec8563f4/src/mzsane/sampling/condition_bn.py

5. The bootstrapping evaluator chooses a validation loader if present, but falls back to the test loader when no validation set exists. Any run using that fallback has direct test-set model-selection leakage and must not be reported as an untouched test evaluation.  
   Same pinned source as item 3.

6. The README states that the small CIFAR-10 sample is not the exact models used in the paper and will produce different results. The sample is suitable for pipeline smoke tests, not an automatic replacement for the paper's full zoo.

## Taxonomy

| Mechanism | In the inspected example? | ORIGIN strict H1? |
|---|---|---|
| Weight-space model generation | Yes | Candidate method class, but protocol has extra target information |
| Target checkpoint anchors | Yes, five | No |
| Target-task validation selection | Yes, 200 candidates ranked; validation preferred, test fallback | No |
| BatchNorm recalibration | Yes, 50 forward iterations | No |
| Gradient fine-tuning | Configured to zero epochs | No update is performed in this specific config |
| Pruning | Not established by this sampling config | Separate method |
| Distillation | Not established by this sampling config | Separate method |

The model-generation backbone itself remains important prior art. This audit does not claim that every MultiZoo-SANE result uses the exact bootstrapped configuration above, nor that every paper result uses test data. It establishes what this pinned, published example configuration does. The exact table/figure-to-config mapping in the paper was not independently traced.

## Implication for ORIGIN

The novelty boundary must be narrower than “heterogeneous weights can generate unseen weights.” Prior work directly studies heterogeneous model zoos and unseen-weight generation:
- Falk et al., *The Impact of Model Zoo Size and Composition on Weight Space Learning* (2025): https://arxiv.org/abs/2504.10141
- Falk et al., *Learning Model Representations Using Publicly Available Model Hubs* (2025): https://arxiv.org/abs/2510.02096
- Schürholt et al., *Model Zoos: A Dataset of Diverse Populations of Neural Network Models* (NeurIPS 2022): https://arxiv.org/abs/2209.14764

A defensible ORIGIN experiment would need to beat the closest weight-space baselines while enforcing a stricter information boundary: no target-family checkpoint anchors, no target samples or labels, no target-conditioned candidate ranking, no BatchNorm recalibration, no target-head fit, and no gradient updates at generation or evaluation time. Hold out task conditions and source lineages. Report a separate anchor-conditioned track if useful; do not conflate it with strict H1.

## Next discriminating experiment

1. Use the public CIFAR-10 CNN-s sample only for a safe loader/metadata smoke test after checksum verification.
2. Inventory every checkpoint's model ID, training-run/seed lineage, epoch, architecture/config hash and license.
3. Group epoch snapshots by training run; never count epochs as independent source lineages.
4. Require at least five independent source lineages and three held-out target lineages before confirmatory scoring.
5. Freeze homogeneous and heterogeneous populations with equal target-family checkpoint exposure, checkpoint count, parameter budget and generator updates.
6. Compare nearest checkpoint, valid aligned interpolation/model soup, PCA/ridge and the published SANE/MultiZoo implementation. Add Task Arithmetic/TIES only for common-base fine-tunes, explicitly labelled merging.
7. Strict inference must use only source weights plus task/architecture metadata. No anchors, images, labels, target validation selection, BN recalibration, gradients, pruning or distillation.
8. Keep a separate adaptation arm for anchor conditioning and calibration if desired. Report it separately.

## Resource and verification record

- Public source code and literature only; no private data, secrets, paid compute or external spending.
- No model weights or dataset archive were downloaded.
- No model training or benchmark scoring was performed.
- The audit is source-level, pinned to the upstream repository tree above.
- ORIGIN main observed at `6a5cb7d60c7142c099a1cedc4b66fbe724558ca9`; this research branch is based on main and does not modify it.
