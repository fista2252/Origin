# ORIGIN Stage 0–2 pilot: research report

**Date:** 11 December 2026 · **Concept:** Project author · **Hardware actually used:** a consumer PC (GTX 1660 Ti 6 GB, driver 621.40, i7-6700K, 16 GB RAM, Windows 10), Python 3.13.15, PyTorch 2.14.1+cu126 (sm_75 supported, verified)
**Status:** exploratory pilot. Every number below was measured in this session; files listed in §10. Nothing was spent.

---

## 1. Verdict in one paragraph

On the controlled synthetic benchmark from the proposal, **H1 did not pass its acceptance criterion in this setup**: adding real heterogeneous auxiliary weights made zero-update generation **worse** (regression generator: −50% vs target-only, 95% CI −70% to −30%, 5/5 seeds), and no better than untrained random weights (−1.5%, CI −9% to +6%). **H2 did not pass its acceptance criterion**: no generator beat nearest-checkpoint retrieval (0.055 NMSE). The only generator that matched retrieval (x0-parameterised diffusion) did so by **copying training checkpoints** (median distance to nearest training net = 2–4% of seed-to-seed distance). The only intervention that helped was **more independent target-task networks** (+21%, CI +20% to +22.5%). These results agree with two independent implementations (ChatGPT, Codex) and with Zeng et al. (CVPR 2026). **No cloud spend is justified.** The hypothesis has *not* yet had a fair test on tasks that share reusable primitives; a subsequent vision follow-up investigates that question (see consolidated review).

## 2. Mathematical and conceptual critique of the proposal

1. **Identifiability.** Zero-update generation can only output functions determined by (architecture, descriptor, zoo). For a held-out task all task information must pass through the descriptor. Auxiliary weights can only help if the descriptor space *shares coordinates* with auxiliary tasks. In the proposal's Stage-1 benchmark, aux descriptors (family one-hot + scalar) share nothing with the target descriptor `a`, so the generator has no channel through which aux content could transfer — a null result was the expected outcome.
2. **Weight-space vs function-space linearity.** The target family is linear *in function space* (`f_a = a f1 + (1−a) f2`), but not in weight space. Averaging two aligned ReLU networks moves their gating boundaries; it does not average their outputs. Measured: aligned weight interpolation 0.137 NMSE vs output-space interpolation (two models, not one) 0.009.
3. **Symmetry.** Hidden-unit permutation must be handled; without alignment the regression generator is useless (1.05 NMSE ≈ predicting the mean). Weight matching (Hungarian, two hidden layers, barycentre over training nets only) fixed it. ReLU positive rescaling was *not* canonicalised in this pilot (limitation).
4. **Deeper units have no meaning in isolation** : a layer-2 unit's incoming weights are indexed by layer-1 units, so any "neuron vocabulary" must encode units *and their relations*.
5. **Sample size.** The effective sample size is the number of independent lineages (here 48 target nets), not the 78k scalars. A 2–3M-parameter generator on 48 vectors will memorise unless strongly constrained — confirmed in §6.

## 3. Literature and novelty (targeted scan, not exhaustive)

| Work | Relevance |
|---|---|
| HyperNetworks (Ha 2016); G.pt (Peebles 2022, includes learning from training trajectories); p-diff; D2NWG (ICLR 2025) | Weight generation is established |
| SANE (Schürholt, ICML 2024); **Falk, Schürholt & Borth 2025** (arXiv 2504.10141) | Studies how **zoo diversity/size** affects generating unseen models — overlaps H1 heavily |
| NFN/NFT, Graph Metanetworks, Geometric Flow Models (2504.03710), NNiT (ICML 2026), DeepWeightFlow, **Piven…Maron 2026** (arXiv 2609.32833, alignment-free permutation-equivariant flow matching) | Symmetry-aware / alignment-free / width-agnostic generation is taken |
| Universal Hypernetworks (2604.02215); A Night at the LLM Zoo (2611.07103); Config2Weights (NeurIPS 2026) | Architecture-conditioned and LLM-scale generation exists |
| **Zeng et al., CVPR 2026** | Current weight generators mostly copy/interpolate; simple baselines competitive — reproduced here |

**Remaining open contribution (candidate only):** an exposure-matched, control-heavy test of whether *other-task* weights improve *zero-update* generation of *held-out task combinations* at fixed architecture. No novelty is claimed.

## 4. Protocol (as run)

- **Target net:** MLP 16→32→32→1, ReLU, 1,633 params. Inputs `x ~ U(−1,1)^16`, fixed train/val/test streams (seeds 1001/2002/3003).
- **Target tasks:** `f_a = a·[sin(2x0+x1)+0.3x2x3] + (1−a)·[cos(x4−2x5)+0.3x6x7]`. Train `a ∈ {0,.2,…,1}` (8 independent nets each = 48), val {.1,.7}, **test {.3,.5,.9}**, extrapolation 1.2.
- **Aux zoo (96 nets):** 4 families × 24 (same-form on other coords; 4×4 grid neighbour products; sequence local differences; periodic). One family (`aux_seq`) trained poorly (NMSE 0.565) — reported, not filtered.
- **Arms** (every step = 32 target + 32 auxiliary slots, identical steps/optimizer/generator size): **A1** aux slots masked; **A2** aux slots replay target; **B** real aux; **B_tl** only the target-like aux family; **C** untrained random nets (same descriptors as B); **C_shuf** real aux with entries shuffled within each tensor; **D** 96 extra independent target nets.
- **Generators:** (i) conditional regression ResMLP, 2.43M params, 3,000 steps; (ii) conditional diffusion ResMLP, 3.27M params, 10,000 steps, cosine schedule T=200, 10 samples per condition. 5 generator seeds per arm. Descriptor only (family one-hot + `a` + Fourier features); no task samples.
- **Baselines** (equal access to target zoo; no test-time selection): random init; nearest checkpoint by descriptor (ties kept); aligned pairwise interpolation; aligned "soup" interpolation; conditional linear-Gaussian (mean and PCA-sampled); nearest + noise (σ tuned on validation only); output-space ensemble (reported separately, not a single model); conventional reference (8 nets trained directly on each test condition, never shown to generators).
- **Metric:** test NMSE = MSE / Var(y) on 4,096 fresh inputs. Every generated state loaded and produced finite outputs.
- **Pre-experiment gates (9 tests, all pass on GPU):** exact codec round-trip; batched forward equals reference; permutation preserves function; matching recovers a known permutation; evaluation never mutates weights (hash); descriptor contains no samples; tiny training learns; generator smoke.

## 5. Results (test conditions, 5 seeds)

| Method | Arm | Test NMSE ↓ | ± sd (seeds) | median sample | worst sample |
|---|---|---:|---:|---:|---:|
| Conventional reference (trained on target) | – | **0.012** | – | 0.013 | 0.030 |
| Output-space interpolation (2 models, not single) | – | 0.009 | – | 0.010 | 0.015 |
| **Nearest training checkpoint** | – | **0.055** | – | 0.061 | 0.096 |
| Nearest + noise (σ=0.01 on val) | – | 0.055 | – | 0.061 | 0.096 |
| Diffusion (x0-param) | D | 0.070 | 0.031 | 0.056 | 2.15 |
| Diffusion (x0-param) | A2 | 0.076 | 0.021 | 0.058 | 1.27 |
| Diffusion (x0-param) | A1 | 0.113 | 0.061 | 0.058 | 1.77 |
| Diffusion (x0-param) | C | 0.113 | 0.057 | 0.060 | 1.43 |
| Diffusion (x0-param) | B | 0.210 | 0.089 | 0.060 | 2.42 |
| Diffusion (x0-param) | B_tl | 0.238 | 0.138 | 0.059 | 1.85 |
| Diffusion (x0-param) | C_shuf | 0.609 | 0.528 | 0.065 | 15.98 |
| Regression | D | 0.118 | 0.003 | 0.079 | 0.21 |
| Aligned interpolation (pairs / soup) | – | 0.137 | – | 0.113 / 0.080 | 0.39 / 0.25 |
| Conditional linear-Gaussian mean | – | 0.140 | – | 0.106 | 0.23 |
| Regression | A1 / A2 | 0.150 | 0.005 | 0.103 | 0.28 |
| Regression | B_tl | 0.204 | 0.024 | 0.142 | 0.38 |
| Regression | C | 0.221 | 0.013 | 0.172 | 0.39 |
| Regression | B | 0.224 | 0.019 | 0.213 | 0.38 |
| Regression | C_shuf | 0.242 | 0.013 | 0.231 | 0.36 |
| Conditional PCA-Gaussian sample | – | 0.331 | – | 0.275 | 0.90 |
| Regression, **unaligned** (H3 proxy) | A2 | 1.051 | 0.002 | 1.034 | 1.13 |
| Random init | – | 1.196 | – | 1.112 | 1.81 |

**Quality score** `(NMSE_random − NMSE_gen)/(NMSE_random − NMSE_ref)`: nearest checkpoint 0.964; best generator (diffusion D) 0.951; regression A2 0.883.

### Paired comparisons (relative improvement of first arm; 95% t-interval over 5 seeds)

| Generator | Comparison | Mean | 95% CI |
|---|---|---:|---|
| Regression | B vs A1 | **−50.0%** | [−69.8, −30.2] |
| Regression | B vs A2 | **−49.6%** | [−68.9, −30.3] |
| Regression | B vs C (random) | −1.5% | [−9.2, +6.3] |
| Regression | B vs C_shuf | +7.0% | [−7.3, +21.3] |
| Regression | B_tl vs C_shuf | +15.9% | [+8.5, +23.3] |
| Regression | B_tl vs A2 | −36.1% | [−57.8, −14.4] |
| Regression | **D vs A2** | **+21.3%** | [+20.0, +22.5] |
| Diffusion | B vs A1 | −111.7% | [−206, −17] |
| Diffusion | B vs A2 | −195.4% | [−354, −37] |
| Diffusion | D vs A2 | +1.5% | [−54, +57] |

**Preregistered thresholds:** H1 required B ≥10% better than A2 and C → **fails** (both generators). H2 required beating the best single-model baseline by ≥10% with novelty → **fails**.

The only content effect: the target-like aux family hurts *less* than shuffled weights (+16%), i.e. aux content is not pure noise — but net effect vs target-only is still strongly negative.

## 6. Memorization (diffusion)

Distance (aligned, standardised) from each generated test sample to the nearest training target checkpoint, divided by the median seed-to-seed nearest-neighbour distance:

| Arm | median ratio | share of samples < 0.2 (near-copies) |
|---|---:|---:|
| A1 | 0.025 | 100% |
| A2 | 0.023 | 100% |
| B | 0.041 | 92% |
| C | 0.033 | 98% |
| D | 0.033 | 53%* |

\*D's other samples copy its 96 extra target nets, which are not in the reference set.

**Interpretation:** the diffusion generator is a stochastic lookup table. Its median sample (≈0.058) equals nearest-checkpoint performance because it *is* a nearby checkpoint; its mean is worse because a few samples land between basins (worst 1.3–16 NMSE). This reproduces Zeng et al. on the reference hardware.

**Diffusion debugging note:** the first diffusion runs (ε-prediction) gave NMSE 30–670. A sampler check with an oracle denoiser reproduced the target to 1.2e-7, so the sampler was correct; switching the network to predict clean weights (x0-prediction) fixed generation. Both are reported.

## 7. Compute measured on the GTX 1660 Ti

| Item | Measured |
|---|---|
| Source zoo: 288 nets × 100 epochs, batched | **6.6 s**, peak 43 MB |
| Weight alignment (all nets) | ~1 s |
| Regression generator (2.43M params, 3k steps) | 21.2 s/run, peak 93 MB alloc / 116 MB reserved, 1.0 ms/sample |
| Diffusion generator (3.27M params, 10k steps) | 78.2 s/run, peak 116 / 136 MB, 23 ms/sample (200 steps) |
| Full pilot (70 generator trainings + baselines) | ~60 min |

VRAM use is < 3% of the card. The bottleneck is per-step Python/kernel overhead, not memory or FLOPs. **This hardware is sufficient for every experiment proposed up to ~10k-parameter targets and zoos of thousands of networks; cloud GPUs would not change any conclusion above.**

## 8. Cross-checks and follow-ups

| Source | Setting | Real other-task weights help? |
|---|---|---|
| This session (GPU) | Fixed-width target, mixture tasks | **No**: −50% vs target-only; equal to random weights |
| CPU pilot | Same benchmark, 16 aux nets, undertrained flows | No: B worst arm (13–35% worse); generators worse than random, so weak evidence |
| Composer pilot (CPU) | 1-D nets, targets = linear sums of primitives, widened output (128–384 units) | Yes, but by construction (exact linear composition = output ensemble); learned ≈ hand-coded |
| Vision pilot (CPU) | sklearn digits, classifier + localiser specialists | Running specialists in parallel works (64% det@50, 2× params); **weight averaging across tasks fails** (≤5%) |

**Follow-up:** The attribute-composition experiment was later completed; see the consolidated review in `../../docs/RESEARCH_REVIEW.md`. The pilot-era smoke results are superseded by the replication.

## 9. Go / no-go

| Decision | Recommendation |
|---|---|
| Cloud compute | **No-go.** Nothing here is compute-limited; measured VRAM < 150 MB |
| Flat-vector ORIGIN on unrelated aux tasks | **Stop.** Falsified on this benchmark by three implementations |
| Diffusion/flow on small zoos | **Stop as-is.** Memorises; needs far more independent lineages or structural constraints |
| Compositional benchmarks with shared primitives (vision-mini) | **Go (local, free).** Only setting where H1 has a plausible mechanism |
| ORIGIN-Zoo scaling sweep (48 → 768 nets, quality-filtered, related aux) | **Go (local, ~1–2 h).** Kill rule: generator's gap to nearest retrieval must shrink with zoo size |
| Real downloaded checkpoints | Later, only after a local positive; license and lineage checks |

## 10. Reproduce (Windows, from this folder)

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu126
.venv\Scripts\python -m pip install numpy scipy
.venv\Scripts\python -m unittest tests -v
.venv\Scripts\python run.py --kinds reg,diffx0
.venv\Scripts\python analyze.py
```

Files: `origin/core.py` (tasks, batched nets, alignment), `origin/gen.py` (generators), `run.py` (pilot), `analyze.py` (tables), `tests.py`, `vision.py` (vision-mini), `results/metrics.csv` (every sample), `results/results.json` (novelty, timings), `results/summary.md`, (historical runtime logs and internal design notes omitted).

## 11. Limitations

One zoo seed; 5 generator seeds; three test conditions that lie *between* training conditions (favours retrieval/interpolation); ReLU scale symmetry not canonicalised; A1 uses fewer FLOPs than other arms (masked slots skipped); no hyperparameter search for any method (equal, zero tuning); the ε→x0 diffusion change was made after observing failure (reported as such); synthetic tasks only — nothing here speaks to real vision/language/audio weights or scale.


**Archive note:** Any mentioned generated checkpoints, binary arrays or execution logs are outputs of the historical scripts and are not included. Regenerate as necessary using the source code.
