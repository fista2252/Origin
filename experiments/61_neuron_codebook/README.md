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

## Results (Kaggle, 22 Dec 2026): FAIL, no shared neuron vocabulary

2 datasets × 3 populations × 50 MLPs, 2,088 rows. Mean test accuracy: Fashion-MNIST 0.888, CIFAR-10 0.510.

**Accuracy points lost when one deep layer (layer 2 or 3) is replaced:**

| Test | Fashion-MNIST | CIFAR-10 |
|---|---|---|
| 1 network, 64 codes for its 256 neurons | −11 to −24 | −22 to −24 |
| 50 networks, 256 shared codes, aligned | −28 to −53 | −32 to −33 |
| 50 networks, 256 shared codes, unaligned | −64 to −78 | −38 to −39 |
| 50 networks, 8,192 shared codes, aligned (64% of 12,800 neurons) | −1 to −2 | −6 to −8 |
| shared subspace, r = 128 of 257 | — | −6 to −8 |
| shared subspace, r = 256 (full rank) | — | 0 |
| 10 unseen networks, codebook from 40 (layer 3, K = 8192) | −29 to −32 | not reached |

- K_needed(1) = 256 for every layer: a single network has no two neurons that can share a code.
- K_needed grows roughly linearly with the number of networks (growth exponent 0.86–0.90).
- G1 (ratio ≤ 0.2): 0/6 on both datasets. The best ratio reached is 0.64, and only where any K reaches the 1-point tolerance.
- G2 (alignment halves K): 0/6.
- G3 (unseen networks): 0/6.
- Alignment does reduce the loss at small codebooks (Fashion-MNIST layer 3, 64 codes: −20 aligned vs −75 unaligned), but not nearly enough.
- The shared-subspace baseline also needs full rank in the deep layers. In the pixel-space first layer, r = 64 is enough, which is already known.

**Run notes:**
- The Fashion-MNIST populations and CIFAR-10 population 0 ran on commit 97d7dfe, before the subspace baseline was added. The first session crashed in CIFAR-10 population 1, and the rerun pulled 4132885. So subspace rows exist only for CIFAR-10 populations 1–2.
- The "G0 FAIL" and "G4 2/6" lines printed by `analyze.py` are artifacts, not results. The random codebook is scored only where some K met the tolerance, and wherever it was scored it lost 55–64 points. The two G4 "passes" are Fashion-MNIST cases with no subspace rows.

**Conclusion:**
- Small MLPs trained from scratch do not converge to shared neuron atoms, either discrete or as a low-dimensional shared subspace. This matches the finding that only 1–5% of GPT-2 neurons are universal (Gurnee et al. 2024).
- The shared subspace reported for model populations (Kaushik et al. 2025) comes mainly from models fine-tuned from a common pretrained base. Shared structure appears to come from shared pretraining, not from training itself.
- Under the rule fixed before the run, **SFS is closed as a "new substrate" claim.**
