# ORIGIN-MoE: exploratory weight-generation pilot

## Research question
Can task-conditioned expert routing reduce interference from related auxiliary checkpoints when generating weights for unseen combinations? This is a small synthetic classification benchmark, not object detection, and not a full CNN generator. No paid compute or external model checkpoints were used.

## Reproduce
Python 3, PyTorch, NumPy, scikit-learn. Run `python -m unittest -v`, then `python run.py`. The script uses CPU and two threads. `results.json` is overwritten by a rerun. `metrics.csv` is a convenience export of the supplied run. The original run reported four passing tests.

## Design
Each of two independent zoo seeds generates synthetic 16x16 RGB images of four shapes in four colors. Four combinations (a different diagonal per zoo) are withheld from backbone and source head training. A frozen CNN provides 32 standardized features. Per zoo, 48 combination heads (12 tasks, four bootstrap fits each) and 32 single-attribute heads (8 tasks, four fits each) are trained. Heads have 33 parameters including bias. Bootstrap head fits share a backbone and data pool, so they are not independent full-network lineages. A separate image stream supports direct-training reference heads; a separate test stream is reserved for evaluation. The generator sees only descriptors and head weights; it never uses images or target labels in its optimization. No target gradient updates are applied to generated heads.

Six architectures: total-capacity dense, active-capacity dense, soft eight-expert MoE, learned top-two MoE with balancing regularizer, fixed semantic routing (color and shape experts), fixed task-specific random routing. Each has a shared residual base. Sparse forward gathers two expert matrices rather than evaluating eight, although single-attribute semantic tasks assign zero weight to the second gathered expert. Semantic and random routers contain an unused learned router for parameter bookkeeping. 32 target and 32 additional slots per step for 120 steps. Target-only uses target replay; other arms use genuine auxiliary weights, permuted auxiliary-to-descriptor correspondence, or Gaussian moment-matched synthetic weights. Two generator seeds per zoo and four arms, 96 runs. Baselines: nearest, mean nearest, ridge, attribute arithmetic, direct target training. Ridge and arithmetic consume source weights and descriptors only. No validation-based model selection or hyperparameter search.

Primary descriptive metric: class-balanced binary cross entropy (BCE), lower better. Also macro average precision (AP, higher better) and balanced error rate (BER, lower better). All four unseen tasks per zoo averaged, then zoo/generator seeds equally averaged. Do not treat generated tasks or heads as independent statistical replications. No confidence intervals claimed with only two independent zoos. Runtime 28.30 s on CPU PyTorch 2.10.0; no physical GTX benchmark.

## Main results (mean balanced BCE)
| Generator | Target replay | Genuine aux | Wrong labels | Gaussian aux |
|---|---:|---:|---:|---:|
| Dense active | .2795 | .3656 | .4351 | .3609 |
| Dense total | .2869 | .3893 | .4194 | .3520 |
| Soft MoE | .2856 | .3756 | .4356 | .3578 |
| Learned sparse | .3724 | .3927 | .5326 | .5564 |
| Semantic sparse | .3065 | .3267 | .6129 | .6500 |
| Random sparse | .6142 | .6350 | .6249 | .5781 |

Direct reference .2510; nearest .8726; mean nearest .5324; ridge target .2861; ridge aux .3427; attribute arithmetic .3426. Semantic aux has 10.6% lower BCE than active-capacity dense aux, but 6.6% higher BCE than semantic target-only and 16.9% higher BCE than the best target-only dense generator. Semantic auxiliary content helps vs wrong labels and synthetic Gaussian aux, not vs target replay. Learned routing also does not beat target-only. Under semantic MoE, genuine aux improves BER (.1186 vs .1321), but AP declines (.5969 vs .6715), so the metric matters. The second zoo has a small semantic aux advantage in BCE; the first has the opposite. No generalization claim. All four software tests passed. See JSON for exact results, route vectors, parameter counts and timing.

## Limitations and next step
Fixed semantic routing is manually supplied, not discovered. The random control is fixed per descriptor, not resampled at inference. Dense parameter counts only approximately match total or active capacity (not FLOPs); routing overhead and training differences remain. No per-task novelty/memorization audit, source quality filter, real-world pretrained CNNs, or full model generation. The comparison is exploratory with only two independent backbones and distinct split patterns; do not generalize to modalities. Next: preregister a larger multi-zoo sweep, factorize expert outputs into shared attribute terms plus combination residual, match capacity and compute, and compare to simple calibrated logit composition. No cloud spending justified.


**Archive note:** Any mentioned generated checkpoints, binary arrays or execution logs are outputs of the historical scripts and are not included. Regenerate as necessary using the source code.
