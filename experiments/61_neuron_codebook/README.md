# Exp 61 — K1: a shared neuron codebook across trained networks

**Question:** once neuron-order symmetry is removed, are independently trained networks built from a small shared vocabulary of neurons? If they are, a model can be written as "code IDs plus one scale per neuron" instead of free weights. This is the cleanest test of the SFS "atoms below weights" idea on real trained networks.

Exp 60 (1-D toy atoms) failed every gate, and an independent review found design flaws in it. The review recommended this as the one SFS-specific experiment worth running. If it fails, SFS is closed as a "new substrate" claim.

## Setup

- **Datasets:** Fashion-MNIST and CIFAR-10, standardised pixels.
- **Populations:** 3 per dataset (reps 0–2). Each population has 50 MLPs, in → 256 → 256 → 256 → 10 with ReLU, trained for 20 epochs with Adam. Every model has its own seed and its own data order.
- **Alignment:** every model is aligned to model 0, layer by layer. Units are matched by activation correlation on 5,000 training images (Hungarian matching). Each permutation is also applied to the next layer's columns, so the network computes exactly the same function.
- **Neuron form:** a neuron is its incoming vector [w, b]. With ReLU it is written exactly as (unit vector) × (norm).
- **Codebook:** spherical k-means (K codes) on the unit vectors of one layer, taken from the first m models. Each neuron is replaced by its nearest code times its own norm. Only that layer is changed; test accuracy is then measured.
- **Grid:** m ∈ {1, 2, 5, 10, 25, 50}; K ∈ {16 … 8192}. At m = 1, five separate single-model codebooks are fitted and averaged.

**K_needed(m):** the smallest K at which the mean test-accuracy drop is at most 1.0 point.

**Controls:**
- unaligned: the same pipeline without the permutation;
- random: a codebook of random unit vectors;
- held-out: a codebook from the first 40 models, applied to 10 models it never saw.
- **shared weight subspace (main baseline):** the continuous form of the same idea, as in *The Universal Weight Subspace Hypothesis* (Kaushik et al., arXiv 2512.05117, 2025). Every raw neuron [w, b] of the aligned models is projected onto the top-r principal directions of all pooled neurons, with the mean included. This costs r coefficients per neuron (16 bits each), against log2 K + 16 bits for a code ID plus its scale. The shared dictionary (K or r vectors) is stored once and is not counted per neuron for either method.

The comparison that decides the question is a shared codebook against one codebook per model (Deep-Compression-style per-model quantisation). With no shared vocabulary, a shared codebook for 50 models needs about 50 × K_needed(1) codes.

## Pre-registered gates

Each gate is checked for layers 2 and 3, the deep layers. Layer 1 is in pixel space, where shared Gabor-like or blob filters are already known. A gate passes when it holds in at least 2/3 of (rep, layer) cases on **both** datasets.

| Gate | Pass condition | Meaning |
|---|---|---|
| G0 | A random codebook drops accuracy by more than 5 points at the same K | sanity check |
| **G1** | K_needed(50) / (50 × K_needed(1)) ≤ 0.2 for aligned models | the shared codebook needs at least 5× fewer codes than separate per-model codebooks |
| G2 | aligned K_needed(50) ≤ 0.5 × unaligned K_needed(50) | the symmetry removal is what creates the sharing |
| **G3** | the held-out drop at K = K_needed(50) is at most 2 points | **unseen** networks are already written in the existing vocabulary |
| **G4** | at a drop of at most 1 point, the codebook uses fewer bits per neuron than the shared subspace (r_needed at m = 50) | discrete atoms add something beyond the published shared-subspace result |

**Headline:** "trained networks share a small neuron vocabulary in deeper layers" needs **G1 and G3** to pass.
- If G1 passes and G3 fails, the codebook memorises the population rather than describing networks in general.
- If G1 fails, there is no shared vocabulary at this scale, and SFS should be closed.
- If G1 and G3 pass but G4 fails, the sharing is real but is already explained by the known shared-subspace result: nothing new, and SFS should be closed as a novelty claim.

`analyze.py` also prints the growth exponent of K_needed against m: an exponent of 1 means no sharing, near 0 means one fixed vocabulary. It also prints bits per neuron, which is log2 K + 16 for a half-precision scale, against 32 × (fan-in + 1) for the original fp32 weights.

## Run

- **Kaggle:** see `kaggle/EXP61.md`. Fashion-MNIST runs on GPU 0 and CIFAR-10 on GPU 1, expected 30–60 minutes.
- **Locally:** `python run.py fmnist 0 1 2`. `ORIGIN_QUICK=1` runs a 20-second smoke test on sklearn digits.
- **Analysis:** `python analyze.py results.csv`.

**Limits and prior work:**
- Small MLPs on small image datasets. A pass would motivate repeating the test on CNNs and pretrained models; it would not prove the vocabulary is universal.
- Related prior work: Git Re-Basin (Ainsworth et al. 2023), Entezari et al. 2022, Convergent Learning (Li et al. 2016), Deep Compression (Han et al. 2016).
