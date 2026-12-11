# ORIGIN: Universal Weight-Space Foundation Models
## Original falsifiable research proposal (historical, not a demonstrated result)

**Concept proposed by:** Project author  
**Version:** 0.1 | **Date:** 10 December 2026  
**Status:** Research hypothesis; no experiments have yet been executed. This is not a claim of novelty, a completed paper, or a demonstration of working universal weight generation.

---

## Abstract

Contemporary foundation models typically acquire capabilities through iterative optimization on observations such as text, images, audio, video, or environment interactions. ORIGIN proposes a complementary paradigm: a generative foundation model whose primary training modality is the parameters of already-trained neural networks across diverse tasks and architectures. The central hypothesis is that heterogeneous populations of neural network weights contain transferable structural regularities which, when learned jointly, improve the generation of useful weights for a target model beyond what can be achieved using target-family weights alone or simple weight-space baselines. The intended long-term outcome is conditional synthesis of executable neural networks, ideally without gradient-based training of the generated target. We separate zero-update functional generation, initialization transfer, and extrapolation to novel tasks, architectures, or scales; none implies the others. We propose a controlled, low-compute experimental program, beginning with synthetic task populations and progressing to small language, vision and audio networks. Success requires functional evaluation, lineage-disjoint splits, symmetry-aware novelty tests, strong retrieval/interpolation baselines, and matched resource comparisons. A negative result is scientifically useful. The initial prototype is designed for a single GTX 1660 Ti with 6 GB VRAM and 16 GB system RAM.

## 1. Motivation and research question

A trained neural network is a structured numerical representation of a learned function. Public repositories contain weights from language models, diffusion systems, vision networks, speech models, video generators, reinforcement learning policies and other machine learning systems. Instead of using only the data that originally trained these networks, can we treat their parameters as a new learning modality?

ORIGIN is not merely a generator of LLM checkpoints. It is a proposed **universal weight-space foundation model** that learns across heterogeneous populations of trained neural networks. Its intended output is a complete, usable parameterization of a requested target architecture, eventually with architecture synthesis as a distinct extension.

Three questions must be kept separate:

1. **Representation transfer:** Can weights from unrelated tasks or architectures improve a learned representation of another network's parameters?
2. **Functional synthesis:** Can this representation generate complete target weights that perform a specified task before any target-model optimization?
3. **Generalization:** Can the generator produce useful functions outside its source checkpoint population, rather than retrieving or interpolating existing solutions?

The strongest long-term claim would be synthesis of previously unseen model families or larger models with useful capabilities. It is deliberately not the initial acceptance criterion.

## 2. Relationship to prior work and novelty boundary

The broad idea of predicting neural-network parameters is already established. ORIGIN must earn novelty through its specific methods or experimental evidence, not a new name.

- **HyperNetworks** (Ha, Dai, Le, 2016/2017): networks that produce parameters for other networks. [1]
- **G.pt** (Peebles et al., 2022): generative modeling of neural-network checkpoints, including learned optimization. [2]
- **D2NWG** (2025): conditional diffusion-based parameter generation. [3]
- **Learning Model Representations Using Publicly Available Model Hubs** (Falk et al., 2025): heterogeneous public model populations and cross-modality transfer. This is especially close to ORIGIN; the language transfer example is useful initialization followed by training, not proof of zero-update language synthesis. [4]
- **Universal Hypernetworks for Arbitrary Models** (2026 preprint): architecture-flexible hypernetwork generation. [5]
- **Generative Modeling of Weights: Generalization or Memorization?** (CVPR 2026): four investigated generators were dominated by copying/interpolation and simple baselines were competitive; a central threat to ORIGIN's evaluation. [6]
- **A Night at the LLM Zoo** (November 2026 preprint): conditional full-checkpoint language-model synthesis using a curated population of GPT-2-style models, with 51M, 124M and 355M tiers. This is not evidence that arbitrary cross-modality transfer or scale extrapolation works. [7]

**Potential contribution:** a rigorous test of whether *additional heterogeneous weight data* improves complete zero-update target-model synthesis, under matched target exposure and compute, with explicit tests for nontrivial functional novelty and held-out task conditions. The proposed architecture is a candidate, not necessarily novel. An AI research agent must review the latest literature, including cited works and follow-up papers, before claiming any novelty. If prior work has already answered the proposed question, replicate it or revise the research question explicitly.

## 3. Formal problem and information boundary

Let a source record be `r_i = (W_i, A_i, c_i, m_i)`, where:

- `W_i`: the complete model state (trainable tensors and necessary non-trainable buffers);
- `A_i`: a typed architecture specification, including operations, dimensions, connectivity, tensor roles, input/output contract and parameter-sharing rules;
- `c_i`: task conditioning information available at generation time, e.g. task ID or a known mixture coefficient;
- `m_i`: provenance metadata, including seed, dataset, parent checkpoint, training stage, license and hyperparameters where known.

Learn a generator `G_phi` that approximates a conditional distribution of weights:

```
W_hat ~ p_phi(W | A, c)
y_hat = F_A(x; W_hat)
```

At zero-update inference, `G_phi` produces a complete state for the target, which is loaded into `F_A` and evaluated without optimizer steps, gradient-based refinement, distillation, or batch-normalization recalibration using target data. Fixed decoding and predetermined symmetry transforms are permitted. The strict track does not require reference target weights, a trained target seed model, target examples, or a search guided by target evaluation. If these are used, label the experiment as initialization, editing, inpainting, or adaptation instead.

**Primary track (weights + metadata):** ORIGIN is trained on parameter tensors and structural/task metadata only. Original task examples may be used to create the source zoo and to evaluate generated targets, but not in ORIGIN's optimizer, model selection based on held-out test data, or inference. This is not a claim that no data or training is ever used anywhere.

**Secondary track:** a behavioral objective based on original observations or teacher outputs is allowed only as a separately reported ablation. If a trainable surrogate is fitted to task observations, it violates the primary track. In all tracks, validation and test tasks must be disjoint as specified below.

A task completely unspecified by its architecture is not identifiable from weights alone. Even identical architectures can implement contradictory functions. Task descriptors must provide enough information to make the requested output meaningful, but must not leak a reference solution, hidden target weights, or target evaluation samples. ORIGIN cannot conjure arbitrary new factual knowledge that is absent from its training information. Nontrivial task generalization is an empirical question, not an assumption.

## 4. Falsifiable hypotheses

| ID | Hypothesis | Null / alternative explanation |
|---|---|---|
| H1 (primary) | A heterogeneous source zoo improves zero-update target performance versus a homogeneous source zoo at equal target exposure and compute. | Diversity adds no benefit, hurts performance, or the benefit disappears under matched controls. |
| H2 | Generated models outperform simple retrieval, aligned interpolation, and statistical generation baselines on held-out task conditions. | Generator merely copies or mixes source checkpoints. |
| H3 | Structure-aware weight encoding outperforms naive flattening under the same capacity and compute. | Performance comes from model size, memorization, or generic statistics rather than structure. |
| H4 | A heterogeneous generator improves zero-update generation on an unseen target architecture of similar scale. | Architecture transfer only helps initialization or cannot handle unseen tensor roles. |
| H5 (exploratory) | Training on optimization trajectories predicts useful later-stage weights without target optimization. | The generator only reproduces memorized trajectories or requires an initial trained target. |
| H6 (long-term) | Cross-modality transfer extends from small real vision/audio/language models to larger target models. | Improvements do not scale, or target-specific information dominates. |

H1 is the first research priority. H2 is essential for a strong generation claim. H3–H6 are separate experiments, not mandatory for the first pilot. A result on synthetic tasks is not proof of language, audio, or video transfer.

## 5. Candidate architecture

### 5.1 Minimum viable ORIGIN (v0)

Start with a conditional joint generator of small fixed-shape parameter vectors. Avoid a massive transformer, vector quantization, or billion-parameter checkpoints before the first baseline comparison.

```
source checkpoint + task metadata + architecture metadata
       -> deterministic weight serialization / normalization
       -> conditional shared latent model or vector denoiser
       -> joint generated parameter vector
       -> inverse normalization / strict state reconstruction
       -> complete executable target network
```

Suggested implementation: PyTorch, FP32, conditional MLP denoiser or low-dimensional conditional VAE. A conditional Gaussian/PCA generator and direct regression model are mandatory inexpensive comparators. The denoiser predicts noise or velocity in standardized weight coordinates. Example diffusion objective:

```
w_t = sqrt(alpha_bar_t)*w + sqrt(1-alpha_bar_t)*epsilon
L = E[ ||epsilon - D_phi(w_t, t, A, c)||^2 ]
```

For v0, treat the entire fixed-size vector jointly to preserve dependencies across layers. Use a shared model context and role/position information when introducing blocks; generating each matrix independently is unlikely to yield a coherent network. Fit all normalization statistics on training checkpoints only; handle biases and near-zero variance robustly. Test exact flatten/unflatten, shape validation and functional equivalence before training a generator.

### 5.2 Structure-aware ORIGIN (v1+)

For variable shapes and architectures, encode each operation and tensor as a typed graph or sequence. Suggested metadata: layer index, semantic role (embedding, query/key/value, MLP, norm, convolution, bias), tensor shape, chunk index, fan-in/out, residual connections, shared parameters and input/output modality. Mask padding in losses and preserve scale information.

Use a hierarchical design with a global model latent, layer latents, then tensor-block decoding, so related matrices are synthesized consistently. Explore flow matching or latent diffusion once simple baselines fail. A block size of 128–512 scalars is a starting point, not a proven optimum. Avoid full attention over millions of weight tokens; use local/hierarchical attention or graph message passing. At larger scales, stream tensors to disk rather than materializing all weights and activations on GPU.

### 5.3 Symmetry, compatibility and provenance

For a two-layer network with hidden units, consistent permutation of hidden neurons and adjacent weights can preserve the function. Positive scaling can also preserve some ReLU networks, but not arbitrary architectures. Apply only valid architecture-specific transformations; do not independently shuffle layers or weights. Compare symmetry augmentation to alignment/canonicalization (e.g. weight matching to a training-only reference) and naive flattening. Quantify residual ambiguity and validate that transformations preserve outputs numerically. Never use an oracle held-out checkpoint for alignment at inference.

Handle tokenizer/vocabulary, normalization buffers, tied weights, convolution geometry, and architecture code as part of the runnable target contract. Model files alone do not guarantee executability. Use trusted architecture implementations, `safetensors` or safe tensor-only loading; do not run arbitrary remote repository code. Respect licenses, track ancestry, and exclude unknown-lineage models from the strictest claims.

## 6. Local experimental protocol (start here)

### Stage 0 — environment and smoke test

Use a Python virtual environment and a PyTorch CUDA build supporting Turing / `sm_75`. Check driver and available memory (`nvidia-smi`). Install from the official PyTorch selector [8] rather than assuming a current build supports this GPU. Start with Python 3.11 if compatible; pin dependencies after verifying them.

```python
import torch
print(torch.__version__, torch.version.cuda)
print('CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))
    print(torch.cuda.get_device_capability(0))
    print(torch.cuda.get_arch_list())
    x = torch.randn(256, 256, device='cuda', requires_grad=True)
    (x @ x).square().mean().backward()
    print('CUDA forward/backward passed')
    print('free,total bytes:', torch.cuda.mem_get_info())
```

The first benchmark is a tiny source network and a tiny generator. Log wall time, peak allocated/reserved VRAM, system RAM and disk. Check that generated files reload and execute. If CUDA is unavailable, fix the environment or use CPU for the smoke test; do not rent a GPU to solve a software setup problem.

### Stage 1 — controlled synthetic zoo, identical parameterization

**Purpose:** test whether heterogeneous *task* weights transfer without the confounding factor of different tensor shapes. These tasks are synthetic modality proxies, not real cross-modality evidence.

- Target architecture: MLP `16 -> 32 -> 32 -> 1`, ReLU or GELU, biases, scalar regression output. Total 1,633 parameters. Use one activation consistently in v0; ReLU permits useful scaling-symmetry controls.
- Deterministic input generator: `x ~ Uniform(-1,1)^16`. Create fixed independent train/validation/test streams with recorded seeds. Normalize targets using training-only rules and keep task scales comparable.
- Target task family: `f_a(x) = a*f1(x) + (1-a)*f2(x)`, where `f1` and `f2` are fixed nonlinear functions of the same input, e.g. `sin(2*x0 + x1) + 0.3*x2*x3` and `cos(x4 - 2*x5) + 0.3*x6*x7`. Define functions and task splits before training. The generator sees family ID and `a`, not examples or analytic formula coefficients beyond those descriptor values.
- Auxiliary task families: small flattened grid/spatial feature regression, ordered-sequence/local-difference regression, periodic signal regression. Use the same input/output sizes, architecture and broadly comparable output scales; define deterministic functions distinct from target functions. Include a target-like auxiliary family if possible. Do not give the generator direct access to task samples.
- Source target conditions: e.g. `a in {0, .2, .4, .6, .8, 1}`. Validation conditions `.1, .7`; untouched test conditions `.3, .5, .9`. A separate extrapolation stress test at `a=1.2` may be reported after the main test. A fixed task can test seed generalization but not task generalization.
- Start with 8 independently trained source models per target condition (48 models) and 16 auxiliary models distributed across the three auxiliary families. Train each source on ~2,048 synthetic examples, batch 64–128, up to 50 epochs, Adam/AdamW around `1e-3`. Use validation-based early stopping with a fixed rule if needed. These are trial defaults. If reference task learning is poor, fix the source task/architecture before starting the registered generator comparison.
- Scale to 16–32 independent initializations per condition and 100–300+ auxiliary checkpoints only if needed. Intermediate checkpoints are optional for H5, never independent lineages. All checkpoints from one training run stay in one partition. For a test-task reference train conventional models on the test-condition training split separately, keep their weights entirely out of ORIGIN and all weight baselines. Their final performance is a reference, not a generator input.
- Record seeds, family, mixture value, architecture, initialization, checkpoint step, parent lineage, task metrics and source training cost. Do not discard weak generated samples post hoc. Predefine source quality filtering and apply it across arms.

### Stage 2 — matched comparison (critical)

Use identical architecture, optimizer, training updates, generator parameter count, sampler, and target evaluation across experimental arms. Same target source lineages in A, B and C. Tune only on designated validation conditions with equal search budgets.

| Arm | Weight population | Purpose |
|---|---|---|
| A | Fixed target zoo, sampled repeatedly | Target-only reference with same target exposures as B and C in an explicitly matched schedule; remaining auxiliary slots replay target samples (report additional target exposures separately). |
| B | Same fixed target zoo + real heterogeneous auxiliary weights | Test diversity benefit. |
| C | Same target zoo + architecture-matched random/untrained or structure-destroyed auxiliary weights | Distinguish meaningful learned weights from regularization or marginal statistics. |
| D | Target-only zoo with extra independent target models, if budget permits | Match distinct checkpoint count and compare diversity versus more relevant data. |

**Implementation note on exact exposure:** A cannot simultaneously fill all auxiliary slots with target samples and have identical target exposures. Use two separately named controls: A1 has exactly B's target batches and skips/masks the auxiliary loss slots (match schedule and report actual FLOPs); A2 replaces auxiliary slots with target replays (match total updates/tokens, with greater target exposure). B versus A1 tests augmentation at fixed target exposure, and B versus A2 tests the fixed compute budget. B versus C is the strongest exact target-exposure and compute matched comparison. D matches unique source counts when feasible. Do not collapse these controls into a falsely matched single comparison. Keep the loss weighting, target/aux ratio, and update accounting explicit; log effective target tokens and total tokens/FLOPs.

Run a cheap pilot with 2 generator seeds and a final confirmatory comparison with at least 5 independently trained generator seeds, 10 unconditional-within-condition samples each, and every held-out target condition. Increase seed count if uncertainty is wide. Random seeds are not independent evidence of new tasks; report paired per-condition differences and uncertainty separately.

### Stage 3 — real modality and architecture transfer

Only after Stage 1–2. Begin with small real networks, not full diffusion or video checkpoints. Use e.g. sklearn digits or MNIST classifiers, a tiny character-level next-token language model on a licensed corpus, and a small audio classification network (e.g. Speech Commands subset). Distinct label/token vocabularies need explicit target specifications. Use fixed target architecture in the first comparison; next vary width, depth or layer type while holding task fixed. Test an architecture not seen by the generator, with metadata only at generation. Real task data and test sets are not generator inputs in the primary track. Start with a few small models (10k–100k target parameters) and validate conventional reference training before building a larger zoo. Count actual independent training lineages; public fine-tunes sharing a base must be grouped by ancestry. For public checkpoints, inspect licenses and use a manifest before downloads. Sampling whole model families or tensor blocks is preferable to downloading everything.

## 7. Baselines, evaluation and decision criteria

### Mandatory baselines

1. Random initialization (standard architecture-specific initialization).
2. Single nearest source checkpoint, selected using the provided descriptor only, not held-out test performance.
3. Aligned interpolation between nearby source conditions; include aligned averaging/model soups where applicable.
4. Source checkpoint plus random noise (tuned on validation).
5. Layerwise Gaussian sampling / conditional PCA or low-rank joint Gaussian; direct conditional regression as a cheap learned baseline.
6. Conventionally trained target reference with same architecture, separate training data and full cost; not a fair zero-update competitor, but a quality ceiling/reference rather than guaranteed upper bound.
7. Optional cost-matched conventional training for the amortized compute question; optional prediction ensemble reported separately because it is not a single generated model.

Give baselines equal access to permitted source weights, task conditions and validation tuning; no test-time oracle checkpoint selection. If an architecture changes and a baseline is undefined, label it and provide a compatible architecture-aware alternative rather than scoring it zero.

### Metrics and anti-memorization checks

Primary metric in synthetic tasks: MSE normalized by target test variance (NMSE); lower is better. Also report raw MSE, per-condition results and calibration where relevant. In real tasks use held-out accuracy, cross-entropy/perplexity, or modality-specific metrics. Report all generated samples (mean/median, dispersion, failures), not just best-of-N. A generated target must load strictly and return finite outputs for every test input. Do not recalibrate with test examples.

- Weight-space novelty: distance to nearest training checkpoint before and after valid alignment; compare with distances between independent conventional runs; report normalized distance and per-layer metrics.
- Interpolation check: distance to nearest pairwise mixture or low-dimensional source span after alignment, using a predetermined computational budget.
- Functional novelty: prediction disagreement or output distance on fixed held-out probes relative to source checkpoints/interpolants and independent target reference networks. Distance alone is not success; a random bad model is novel but useless. Similar functional outputs can be desirable on a fixed task, so report novelty on held-out conditions and interpret against independent-reference variability.
- Lineage and duplicates: hash exact checkpoints, group shared parents, use metadata and approximate similarity for near-duplicates. Never split by tensor chunks or checkpoints from the same lineage across train/test. Generator validation conditions and final test conditions are disjoint.
- Compute and storage: source zoo creation cost, generator training, generation latency, peak VRAM, disk size, target reference cost, and any extra selection or adaptation cost. Report generation without training separately from total lifecycle cost.

### Proposed preregistered thresholds (modifiable before final test only)

- **Pipeline pass:** all round-trip tests pass and 100% of generated v0 states load with finite outputs.
- **H1 practical support:** B reduces mean test NMSE by at least 10% relative to A2 and C (relative improvement defined as `(baseline - B)/max(baseline, 1e-8)`); B vs A1 is also reported. Show paired uncertainty intervals across generator seeds and conditions; seek an interval excluding zero improvement, and replicate on a second independently designed target task family. With only three conditions and five seeds, intervals are exploratory, not proof of population-wide generalization.
- **H2 stronger support:** on held-out task conditions, B beats the strongest validation-selected single-model baseline by at least 10% relative NMSE, has useful absolute quality (predefine, e.g. NMSE <= 0.25), and passes novelty diagnostics relative to independent source/reference models. A small reduction in MSE alone is insufficient if the result is effectively interpolation.
- **Strong zero-update quality (stretch):** define `quality = (NMSE_random - NMSE_generated)/(NMSE_random - NMSE_reference)` using aggregate matched metrics and a meaningful positive denominator. A value of 0.8 recovers 80% of the improvement over random initialization achieved by conventional training. This is not a universal threshold; report raw results and cases where the denominator is invalid.
- **Negative / inconclusive:** no robust improvement, baseline dominates, poor absolute performance, replication fails, or data/compute imbalance explains the apparent gain. Record this as such rather than expanding to a larger model automatically.

### Results table to populate with actual runs only

| Arm | Test NMSE mean | Uncertainty | Quality | Nearest-source distance | Train GPU-hours | Peak VRAM |
|---|---|---|---|---|---|---|
| A1 | TBD | TBD | TBD | TBD | TBD | TBD |
| A2 | TBD | TBD | TBD | TBD | TBD | TBD |
| B | TBD | TBD | TBD | TBD | TBD | TBD |
| C | TBD | TBD | TBD | TBD | TBD | TBD |
| D (optional) | TBD | TBD | TBD | TBD | TBD | TBD |
| Best simple baseline | TBD | TBD | TBD | TBD | TBD | TBD |
| Conventional reference | TBD | TBD | TBD | N/A | TBD | TBD |

## 11. Limitations and unresolved research questions

- Numeric weight distributions can be similar while behavior differs; symmetries can obscure meaningful comparisons. A good reconstruction loss is not a reliable substitute for actual performance.
- The effective source population size is the number of sufficiently independent lineages and tasks, not the total scalar count. Millions of weights from one checkpoint are not millions of independent models.
- Architecture, input representations and task semantics are required to identify a function; weights-only generation may be underdetermined for unseen tasks.
- Small shared-shape synthetic models do not represent the complexity of actual multimodal networks. Real-modality transfer and architecture extrapolation need separate evidence.
- Weight encoding, symmetry alignment and generator design may need architecture-specific adaptations. Universal serialization is not itself universal learning.
- The illustrative training hyperparameters, thresholds and budget are design choices made for feasibility, not empirically optimized values. Freeze or explicitly revise them before final tests.
- No actual experiments, PC inspection, GPU throughput measurement, or cloud reservation were performed in writing this proposal. The file is a starting research plan, not results.

## References and implementation resources

1. Ha, Dai, Le. *HyperNetworks*. https://arxiv.org/abs/1609.09106
2. Peebles et al. *Learning to Learn with Generative Models of Neural Network Checkpoints*. https://arxiv.org/abs/2209.12892 — implementation: https://github.com/wpeebles/G.pt
3. *Diffusion-based Neural Network Weights Generation*. ICLR 2025. https://proceedings.iclr.cc/paper_files/paper/2025/hash/f74d79573d71078848973009d0e99bdb-Abstract-Conference.html
4. Falk et al. *Learning Model Representations Using Publicly Available Model Hubs*. https://arxiv.org/abs/2510.02096
5. *Universal Hypernetworks for Arbitrary Models*. 2026 preprint. https://arxiv.org/abs/2604.02215
6. *Generative Modeling of Weights: Generalization or Memorization?* CVPR 2026. https://boyazeng.github.io/weight_memorization/ — code: https://github.com/boyazeng/weight_memorization
7. *A Night at the LLM Zoo: Data Conditioned Flow Matching for Generating Pretrained LLM Weights*. November 2026 preprint. https://arxiv.org/abs/2611.07103
8. PyTorch installation: https://pytorch.org/get-started/locally/ ; NVIDIA CUDA capabilities: https://developer.nvidia.com/cuda-gpus ; CUDA precision support: https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html
9. RunPod GPU pricing: https://www.runpod.io/product/cloud-gpus
10. Vast.ai live pricing guide: https://vast.ai/article/how-much-does-it-cost-to-rent-a-gpu-in-the-cloud-live-pricing-guide

---

**Central research question:** Can a model learn enough transferable structure from diverse trained neural networks to generate useful, previously unseen neural network weights without individually training the target model — and can it beat the simplest alternative explanation?
