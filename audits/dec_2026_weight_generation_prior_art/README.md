# December 2026 weight-generation prior-art update

**Reviewed:** 17 December 2026. This is a literature audit, not an ORIGIN experiment and not an independent reproduction of the cited papers.

## New papers that change the baseline map

### Config2Weights (arXiv:2612.18451, submitted 11 Dec 2026)

Soro et al., *Config2Weights: Generating LLM Initializations from Architecture Configurations*.

- Proposes direct configuration-to-weight mapping and a conditional latent-flow variant over a pretrained weight VAE.
- Covers LoRA adapters and full model weights, including held-out architecture/configuration settings.
- The abstract reports up to +12.35 HellaSwag points for generated adapters over random initialization, early pretraining gains for full weights, and functional policies for eight unseen robotics-policy architectures without fine-tuning.
- **Classification:** mixed. Adapter initialization followed by training is initialization transfer/adaptation, not strict H1. Full model generation and the no-fine-tuning policy result are more directly relevant to zero-update synthesis, but the paper's exact information boundary and evaluation protocol must be checked before comparing with H1/H2.
- Treat this as a mandatory recent baseline/reference, not as independently verified evidence.

Primary source: https://arxiv.org/abs/2612.18451

### Weight Space Reasoning (arXiv:2612.13259, submitted 8 Dec 2026)

Grävinghoff et al., *Weight Space Reasoning: Reading and Writing Weights of Computer Vision Models*.

- Uses general-purpose LLMs prompted with compact per-layer statistics or learned model embeddings to infer model properties and generate/improve small image classifiers.
- The abstract reports that compact statistics are much more token-efficient than raw weights and that generated small networks reach modest accuracy.
- **Classification:** prompt-time weight reasoning and weight writing. This is not the same as a dedicated weight-population generator; distinguish generation from a pretrained LLM's prompted construction and from any few-shot demonstrations or target model inputs.
- This suggests a low-cost baseline family for H2: statistics-only prompt, embedding-only prompt, raw-weight prompt where feasible, and a simple hand-coded/statistical generator. Any target labels or examples must be disclosed separately.

Primary source: https://arxiv.org/abs/2612.13259

### NNiT (ICML 2026)

Kim et al., *NNiT: Width-Agnostic Neural Network Generation with Structurally Aligned Weight Spaces*.

- Uses Graph HyperNetworks with a CNN decoder to structurally align weight spaces, then patch-tokenizes weight matrices and jointly models architecture tokens and continuous weight patches.
- Reports functional MLP generation across unseen widths/topologies, including robotics policies and MNIST.
- **Classification:** direct weight generation; stronger architectural baseline for H2/H4 than generic flat diffusion. Its task conditioning, source populations, and target-information boundary still need matching before it can be called strict H1.

Primary source: https://proceedings.mlr.press/v306/kim26ay.html

### Established baselines remain mandatory

- SANE (ICML 2024) is a strong weight-space representation/generation baseline: https://proceedings.mlr.press/v235/schurholt24a.html
- MultiZoo-SANE explicitly studies heterogeneous model zoos and zero-shot transfer: https://github.com/HSG-AIML/MultiZoo-SANE
- CVPR 2026's *Generative Modeling of Weights: Generalization or Memorization?* motivates nearest-checkpoint, interpolation, Gaussian/noise, and function-space novelty controls: https://openaccess.thecvf.com/content/CVPR2026/papers/Zeng_Generative_Modeling_of_Weights_Generalization_or_Memorization_CVPR_2026_paper.pdf

## Consequence for ORIGIN

1. Do not describe adapter initialization gains after subsequent training as strict zero-update synthesis.
2. H1 remains the matched-exposure question: heterogeneous source weights versus homogeneous target-family weights, equal target exposure and generator compute, no target instance data/labels/anchors/probes/updates at synthesis.
3. H2 must compare complete generated models against retrieval, aligned interpolation, PCA/Gaussian sampling, SANE/MultiZoo-SANE, and structurally aligned generation where feasible.
4. Record generated-weight performance before any fine-tuning; report post-training performance as a separate initialization-transfer track.
5. Include prompt-based weight reasoning as a distinct baseline only if model access and prompt budgets can be matched. It is not automatically a comparable weight-space generator.
6. No new numerical result is claimed here. The current hosted session has GitHub access but no checked-out repository/PyTorch runtime for executing ORIGIN or reproducing these papers.

## Next discriminating experiment

When a local CPU/GPU checkout is available, prioritize the already frozen independent-donor-bank test for Experiment 09 only if it can be run with five genuinely independent source populations. Separately, prepare a strict H1/H2 comparison protocol that adds a structurally aligned NNiT-style baseline and explicit SANE/MultiZoo-SANE references. Keep initialization/adaptation results in a different table from zero-update functional synthesis. Do not claim a reproduction from abstracts or reported paper numbers.
