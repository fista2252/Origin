# Exp 60 — SFS atom suite

**Question:** do "atoms" taken from a library of source functions or source networks let us build *new* functions from few observations better than generic fitters and ordinary transfer, and does that hold **outside the source grammar**?

Earlier SFS runs (SFS-018/019/025) only tested targets drawn from the same generator as the source library. Exp 60 adds the missing tests: unseen primitive families, composition, real neuron atoms with a shuffled control, an equal-information transfer baseline and a size (MDL) test. All rules below were fixed before any run.

## Setup (per seed)

- Grid: 401 points on [-1, 1]. Observations: n ∈ {8, 16, 32, 64} random points with noise σ = 0.02. Metric: NMSE on the full grid (1.0 = predicting the mean).
- **Source library:** 180 functions, each a random 4-term sum of sine / tanh / Gaussian bump / |x − c| primitives. 30 more are held out for hyperparameter choice only; no method ever tunes on a target.
- **Targets (8 each):**
  - **A in-family:** new functions from the source grammar.
  - **B held-out families:** sums of Legendre high-order, sawtooth, chirp and flat-top pulse primitives, none of which exist in the source library.
  - **C composition:** products, max and nesting of source primitives.

## Methods

| Kind | Method | What it is |
|---|---|---|
| Atom library | `pca` | top-K principal components of the source functions, ridge fit |
| | `dict` | sparse dictionary (48 atoms) learned on sources, OMP fit |
| | `neuron` | every hidden unit of 180 trained 1→16→1 tanh nets, OMP picks k units, output layer fitted: the result is a working tanh network |
| | `atom_algebra` | top-8 PCA atoms plus all their pairwise products (composition by multiplication) |
| Controls | `neuron_shuffled` | neuron atoms with weights and biases shuffled across units (same weight statistics, pairing broken) |
| | `random` | 64 random smooth functions (Gaussian-process samples) |
| Conventional transfer | `mt_feat` | 64 features of a 1→64→64→180 net trained on all sources, ridge head |
| | `mt_finetune` | the same network, head fitted then the whole network fine-tuned on the target observations |
| Generic fitters | `rbf_loo` | RBF kernel ridge, hyperparameters by leave-one-out on the target observations |
| | `rbf_src` | RBF kernel ridge, hyperparameters chosen on source functions |
| | `poly_loo` | Legendre polynomial, degree by leave-one-out |
| | `mlp_scratch` | 1→16→1 tanh net trained from scratch |

Extra sweeps: **E_scale** varies library size S ∈ {20, 60, 180, 540} and atoms K ∈ {4, 8, 16, 24} (PCA vs random atoms). **E_mdl** finds the smallest tanh network that reaches NMSE ≤ 0.1 from 64 observations: one built from k neuron atoms, the other trained from scratch at width k (best of 6 restarts).

## Pre-registered gates

24 seeds. A gate passes when it holds in at least 2/3 of seeds (16/24). Unless stated otherwise, n = 16 and 32 are pooled.

| Gate | Pass condition | Expected |
|---|---|---|
| G1 | On A at n = 16, `pca` beats both `rbf_loo` and `mlp_scratch` | sanity: should pass |
| **G2** | On B, the best atom method beats the best generic fitter (`rbf_loo`, `poly_loo`, `mlp_scratch`). The atom method is chosen per seed, which is optimistic. | **the key test** |
| **G3** | Same as G2, on C | **the key test** |
| G4 | On C, `atom_algebra` beats `pca` | composition operator adds value |
| G5 | On A + C, `neuron` beats `neuron_shuffled` | neuron atoms carry learned structure |
| **G6** | On B + C, `pca` beats `mt_finetune` | atoms beat ordinary transfer |
| G7 | On B, neuron atoms reach NMSE ≤ 0.1 with fewer parameters than scratch training | smaller models |

**Headline claim**, atoms transfer beyond their source grammar, needs **G2 and G3 and G6** to pass.

- If G1 passes and G2 fails, atoms are a good prior inside their family only. That is ordinary basis learning, and SFS should be closed as a "new substrate" claim.
- If G5 fails, neuron atoms are no better than random weights with the same statistics.

## Run

- **Kaggle:** see `kaggle/EXP60.md`. 24 seeds on 2 × T4 take about an hour, with no downloads.
- **Locally:** run `python run.py 0 1 2` (seeds as arguments). `ORIGIN_QUICK=1` gives a 10-second smoke run.
- **Analysis:** run `python analyze.py results.csv`.

**Limits:** synthetic 1-D functions only. Passing would show a transfer effect in a toy setting, not a universal substrate or a method for real models.
