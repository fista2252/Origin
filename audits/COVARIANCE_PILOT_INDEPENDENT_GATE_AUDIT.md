# Independent audit: covariance-prior pilot gate and classification

Date: 2026-12-16  
Base lineage: research/cifar10-sample-readiness-audit  
Scope: source/protocol/result review of the pinned covariance pilot; no model retraining and no new score.

## Decision

The covariance-prior pilot is a completed, bounded **function-approximation / compression** experiment, not strict H1 weight-only synthesis. Its predeclared cross-configuration gate failed. Further covariance-heuristic tuning is not justified by the current evidence.

The pinned pilot commit is `89d676a3e6c17d511ae560a96b09a43197a4e1cb`. Its protocol specifies four split seeds (6201, 6207, 6213, 6219), three configurations (digits MLP, digits CNN, breast-cancer MLP), widths 16/32/64, and six analytic/calibration methods. The primary gate at 32 units required at least 10% lower mean held-out logit NMSE than both isotropic and random-prior baselines in **each** configuration, with accuracy no more than 0.01 below isotropic.

The pilot's own aggregate report gives the following 32-unit means:

| Configuration | Isotropic NMSE | Random-prior NMSE | Full weight-prior NMSE | Decision |
|---|---:|---:|---:|---|
| Digits MLP | 0.021108 | 0.020665 | 0.015041 | Passes both NMSE comparisons |
| Digits CNN | 0.270063 | 0.286404 | 0.246666 | 8.7% better than isotropic: fails 10% gate |
| Breast-cancer MLP | 0.000696 | 0.001086 | 0.000725 | 4.2% worse than isotropic: fails |

Therefore the all-configurations gate fails, regardless of any isolated win. The privileged real-calibration method has lower reported logit NMSE in all three configurations (0.002333, 0.028106, 0.000389 respectively), but it uses 256 real unlabeled training examples and is an adaptation/calibration comparator, not a zero-information method.

## Independent source-level observations

1. The covariance matrix is a heuristic derived from teacher first-layer directions and output salience; it is not a recovered input-distribution covariance. Its protocol correctly labels this limitation.
2. The analytic methods use teacher weights and an exact shallow ReLU feature representation, followed by greedy subset selection and ridge refitting. This is teacher-dependent compression/function approximation. It does not synthesize a new task's complete weights from a heterogeneous source zoo.
3. The CNN is analytically unrolled into a dense shallow feature representation. At 32 units, the reported dense representation has 2,378 scalars while the original compact CNN has 1,024 parameters. It is not a compression at that width; the protocol itself warns against making that claim.
4. The timing field is named selection/fit and excludes Gram construction; it also excludes teacher training. It cannot support lifecycle savings.
5. The pilot's three focused metric tests and three fixed export replays are useful software checks, but do not constitute an independent rerun. The parent full suite was not run, and the raw per-seed NPZ/CSV companion archive was not present in the inspected branch diff. Treat the aggregate numbers as the pilot's published results, not independently recomputed measurements.

## Taxonomy

- **Strict H1 weight-only synthesis:** not tested here. No new target weights are generated solely from a held-out lineage-disjoint source zoo under the original information boundary.
- **Adaptation:** the 256-real-unlabeled-probe comparator is data-informed calibration.
- **Pruning/compression:** selecting a subset of teacher-derived ReLU units is structured feature/unit selection; it does not demonstrate new-task construction.
- **Distillation:** not the central method; the ridge readout approximates teacher logits over selected teacher features. It is teacher-function approximation and should be compared with conventional distillation if pursued.

## Literature boundary

- Schürholt, Mahoney & Borth, ICML 2024, SANE: scalable weight-space representations and sequential processing of weight tokens; its published claims include useful initialization and weight generation. https://proceedings.mlr.press/v235/schurholt24a.html
- Falk, Schürholt & Borth, 2025, heterogeneous model-zoo composition: direct prior art for heterogeneous weight-space learning and zero-shot transfer. https://arxiv.org/abs/2504.10141
- Zeng et al., CVPR 2026, *Generative Modeling of Weights: Generalization or Memorization?*: evaluates novelty against nearest training checkpoints and simple noise/ensemble baselines; warns that high-performing generated weights can be copies or interpolations. https://openaccess.thecvf.com/content/CVPR2026/papers/Zeng_Generative_Modeling_of_Weights_Generalization_or_Memorization_CVPR_2026_paper.pdf

## Next decision

Do not repeat covariance-prior tuning on the same teacher-derived shallow ReLU proxy. The next H1-critical action remains archive-level verification of the public CIFAR-10 CNN sample: download bytes, verify published MD5, inspect members without unsafe deserialization, establish independent training-run lineage and license, and only then freeze a lineage-disjoint strict synthesis comparison. If fewer than five source and three target lineages can be verified, reject this sample for confirmatory H1 and find another permitted corpus.

## Resource and integrity record

No local training, dataset download, private data access, paid compute, or model execution occurred in this audit. Source code and published aggregate protocol/results were reviewed via GitHub. No changes to main, no merge, no force-push, and no repository settings changes.
