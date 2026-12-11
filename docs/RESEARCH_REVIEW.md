# ORIGIN: self-critical review and direction

> **Status: archived 11 December 2026.** The leakage-free confirmation was not run; compositional results remain subject to the instance-exposure confound.

**Date:** 11 December 2026. **Scope:** Combined exploratory experiments on CPU and a consumer GPU; see the per-experiment reports and raw results in `experiments/`. The original review was edited for publication without changing numerical results.

---

## 0. Bottom line

1. **The original ORIGIN claim is not supported.** That claim is a large, universal generator that gets better by training on heterogeneous other-task networks.
   - Unrelated networks made generation worse.
   - No learned generator beat simple retrieval or closed-form methods on any benchmark.
   - Diffusion generators memorised their training checkpoints.
   - A bigger zoo did not close the gap to retrieval.
2. **One narrow effect is real and replicates.** When the target task is a *combination of attributes*, and the task description spells out that combination, weights of attribute networks help build the combination network without training.
   - Across 10 fresh zoos, the gain was 25–31% (10/10 zoos).
3. **That effect does not need a generator.** A ridge regression from descriptor to aligned weights does as well as the deep generator, or better: 0.300 vs 0.313 error with 2-layer heads, and 0.278 vs 0.307 with linear heads. For linear heads, ridge almost matches conventional training (0.273).
4. **The positive result has a confound I found only today.** The "held-out" colour × shape combinations appear in every training image. The backbone and the attribute heads saw red circles; they just never had a red-circle label. That makes this a weaker test than standard compositional zero-shot benchmarks.
5. **Historical recommendation (not executed):**
   - Stop building generator architectures.
   - At most, run one cheap, leakage-free check of the linear compositional effect (§5).
   - Then write it up as a short negative/positive technical note.
   - No cloud spend.

## 1. What was tested, and what happened

| # | Experiment (source) | Question | Result | Verdict |
|---|---|---|---|---|
| 1 | Mixture pilot, GPU, 5 seeds (ours) | Do unrelated aux nets help? | Regression: B **−50%** vs target-only. B ≈ random (−1.5%). D (more target nets) +21% | **H1 failed in this setup** |
| 2 | Same, diffusion (ours) | Can a generator beat retrieval? | Best 0.070 vs nearest checkpoint 0.055. Samples are near-copies (ratio 0.02–0.04) | **H2 failed in this setup; memorisation** |
| 3 | Scaling sweep 48→192→768 nets (ours) | Is quantity the bottleneck? | Nearest 0.055 at every size. Regression 0.131→0.125→0.104. Diffusion 0.077→0.056 (copying) →0.306 (stops copying, degrades). Related aux hurt at every size (0.208/0.181/0.132) | **Kill rule met**: regression gap shrinks slowly, still 2× retrieval; diffusion only matches retrieval by copying |
| 4 | Vision-mini zoo 0, 5 seeds (ours) | Compositional transfer | Regression B 0.316 vs target-only 0.396–0.400; controls 0.43–0.56. Diffusion B +12–17%, not copies | Positive |
| 5 | **Vision replication, 10 zoos (ours)** | Does #4 replicate? | 2-layer heads: B 0.313 vs A2 0.455 (+31%), controls 0.48–0.51, ref 0.211. Linear heads: B 0.307 vs A2 0.408 (+25%), ref 0.273. All 10/10 zoos | **Replicates** |
| 6 | **Ridge baseline on the same 20 zoos (ours, added after #5)** | Is the generator needed? | 2-layer: ridge+attr **0.300** vs B 0.313 (B 4.8% worse, 8/10 zoos). Linear: ridge+attr **0.278** vs B 0.307 (B 10.6% worse, 10/10) | **Generator adds nothing over linear regression** |
| 7 | CPU pilot | H1 | Generators worse than random init | Uninformative (broken generators) |
| 8 | Composer pilot | Additive composition | Learned ≈ hand-specified | Works by construction |
| 9 | Vision pilot | Combining detectors | Parallel specialists work; weight merging ≤5% | Output-space reuse beats weight merging |
| 10 | MoE pilot | Does routing remove interference? | Semantic MoE cuts the damage but aux still hurts (−7%); learned router no help; ridge ≈ best | Partly mitigates interference, no transfer |
| 11 | Stitch V1/V2 | Generate adapters from weights | Hypernetwork recovers 69% (fails gate). Noise-probe closed-form fit recovers 91–98% even at deep cut | **Closed-form wins** |

### One pattern across all 11

| Benchmark | What won |
|---|---|
| Mixture pilot | Output ensemble (0.009) ≫ aligned weight blending (0.137); nearest checkpoint ≫ generators |
| Vision pilot | Running specialists in parallel ≫ merging weights |
| Stitch pilot | Noise probes + least squares ≫ hypernetwork |
| Our vision | Ridge regression ≥ deep generator |
| MoE pilot | Ridge ≈ best generator |

**Simple methods, either probing the networks with inputs or fitting a linear model, matched or beat every learned weight generator we tried.** This is the main empirical lesson of the project. It agrees with Zeng et al. (CVPR 2026).

## 2. Hypotheses: final status

| Hypothesis | Status | Evidence |
|---|---|---|
| H1: heterogeneous other-task networks improve zero-update generation | **Failed for the tested unrelated tasks.** **Supported for attribute→combination tasks**, but a linear model captures it | #1, #3, #5, #6 |
| H2: generator beats retrieval and interpolation with novel samples | **Not supported in the tested settings** | #2, #3, #6 |
| H3: symmetry handling is necessary | **Supported** (unaligned 1.05 vs aligned 0.15). Not shown that architecture-level equivariance beats alignment | #1 |
| H4: unseen architectures | Untested | – |
| H5: training trajectories help | Untested | – |
| H6: cross-modal generation | Untested; no mechanism found | – |
| (Added) MoE routing creates transfer | Not supported; reduces interference only | #10 |
| (Added) Learned stitching generator | Not supported; closed-form probing wins | #11 |

## 3. Self-criticism: what we did wrong

Most serious first.

1. **The ridge baseline came last.** I called the vision result "the first setting where your core idea gets measurable support". That was true only of "attribute weights help", not of "a learned generator is needed". Once ridge was added, the generator lost. Strong simple baselines belong in the first run, not the last. the separate implementation’s MoE report had already shown ridge ≈ generator, and I did not carry that forward.
2. **The vision benchmark leaks composition instances.** Scenes draw colour and shape independently, so red circles appear in the backbone's training images (unlabelled) and in the attribute heads' data (labelled "red" and "circle"). Standard compositional zero-shot protocols remove such images. I did not check this when designing it.
3. **The descriptor hands over the structure.** Colour one-hot plus shape one-hot *is* the factorisation. The generator discovered nothing; it interpolated along axes we supplied. That's fine for testing identifiability, but it is not evidence of "learned computational knowledge".
4. **The initial prediction was wrong.** I predicted linear heads could not benefit (they cannot express AND). They benefit (+25%), and ridge with linear heads nearly matches the reference. the separate implementation’s opposite result is therefore unexplained. Likely causes are its 120 training steps, a BCE metric, and bootstrap fits, but that's speculation.
5. **Decisions changed after seeing results.**
   - Diffusion changed from ε to x0 after failing.
   - The block-AND baseline changed between zoo 0 and the replication.
   - Ridge was added after the replication (λ fixed at 1, untuned, but still post hoc).
   - The replication dropped A1 and used 3 seeds.
   - All are disclosed. None is preregistered confirmation.
6. **The sweep has a compute confound.** Generator steps were fixed across zoo sizes, so diffusion at 768 nets is under-trained relative to 48. The sweep also has no shuffled or random controls for the related-aux arm.
7. **The unit of analysis was wrong until the replication.** Confidence intervals before the 10-zoo run were conditional on a single zoo, so seeds and samples were treated as more independent than they were.
8. **Novelty was measured only against target checkpoints.** Vision-B samples could be near-copies of *attribute* heads; that wasn't checked.
9. **Too many directions, too fast.** About 10 architectures or benchmarks in two days, across multiple implementations, each with its own protocol, metric and dataset. Few results are comparable across benchmarks. Each new idea (MoE, Forge, Stitch, Crosspollinate) arrived before the previous one had its strong baseline.
10. **Outside reports were sometimes read for what they implied rather than what they tested.** For example, stitching success was taken as evidence of shared knowledge. Smith et al. (ICML 2025) show random representations can stitch too, and the missing control is a random source backbone with a fitted adapter.

What went right:
- Several generator comparisons included shuffled, random and wrong-description arms; the stitching experiments lack the critical fitted random-source control.
- Negatives were reported as negatives.
- No money was spent.
- Kill rules were written before running, and we obeyed them.

## 4. What the project actually established

1. On small controlled benchmarks, **learned weight generators do not beat retrieval or closed-form baselines.** Diffusion generators memorise small zoos.
2. **Unrelated other-task weights hurt** a shared generator, and adding more of them doesn't fix it.
3. **Attribute-network weights, after permutation alignment, combine roughly linearly** to give usable combination networks without training. Ridge reaches 0.300 (2-layer) and 0.278 (linear) error, vs 0.211 and 0.273 for trained references.
   - This is close to known *task arithmetic* and *compositional zero-shot* work. It may still be worth a careful note once the leakage confound is removed.
4. **Synthetic-probe fitting outperformed the tested weight-conditioned adapters.** Any weight-only method must beat that baseline first.
5. **Hardware was never the constraint.** Everything ran in < 2 GB of GPU memory on a GTX 1660 Ti.

## 5. Direction

**Stop:**
- Universal weight generator.
- Flat or graph diffusion/flow.
- MoE generator.
- ORIGIN-Forge.
- Learned stitching.
- Cloud compute.
- Any new architecture.

Several implementations lost to simpler methods; the integrated Forge architecture itself was not implemented.

**Unexecuted proposed check:** *leakage-free linear composition.*
- Re-render the vision benchmark so held-out combination objects never appear in any image used for the backbone or source heads.
- Add a second, different attribute family, for example shape × size or digit × colour.
- Run only: target-only ridge, ridge + attributes, the existing generator, shuffled and wrong-description controls, and the conventional reference.
- Use 10 independent zoos, with λ chosen on validation combos only.
- **Gate:** ridge + attributes beats target-only ridge by at least 10% on both families, with the 10-zoo interval excluding 0.
   - **If it fails,** the effect did not generalize under the stricter protocol; the contribution of leakage alone would remain uncertain. Shelve ORIGIN.
   - **If it passes,** write a 4–6 page note, *"Permutation-aligned attribute networks compose linearly for zero-shot combination heads"*, with the negative generator results as context. Position it against task arithmetic and compositional zero-shot learning.

**Then stop either way**, per the Decision Record's shelving rule.

**Track B (synthetic-probe stitching)** is real engineering, but it overlaps with model-stitching prior art and is distinct from the original hypothesis. Pursue it only as a separate project with its own random-source-backbone control.

## 6. Files

- `REPORT.md`: original pilot report.
- `results/`: mixture pilot.
- `results_vision/`: zoo 0.
- `results_rep/`: 10-zoo replication.
   - `mlp_z*` and `lin_z*` hold the generator results.
   - `ridge_*_z*` hold the ridge baselines.
- `results_sweep/`: scaling sweep.
- `vision_v1_frozen.py`: the zoo-0 protocol as run.
- `vision.py`: the current version, which adds the zoo seed, linear heads, the sum-of-attribute-heads block-AND and the ridge baselines.
- `analyze_rep.py`: replication statistics with the zoo as the unit.


## Publication clarification
The original experiments did not include public pretrained LLM, audio, video, or large vision weights. No universal generator or novel algorithm is established. The results are exploratory; earlier runs reuse datasets and lineages. The retained CSV/JSON are historical measurements, not newly rerun experiments. Trained reference models are not upper bounds. No external checkpoint is needed to reproduce the source models.
