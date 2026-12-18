# ORIGIN — cross-architecture head transfer (experiments 43–44)

Review-only CPU pilots, 15 December 2026. Neither passes its local gate. No original strict zero-anchor H1, LoRA, external pretrained model, scientific novelty or V1 claim. External model metadata is available but the actual weights are not accessible in this runtime; 34–36 remain blocked. No paid compute.

## 43: affine bridge and paired-response alignment

Four split seeds; independently initialized CNN and MLP backbones train on digits 0–4 only. A donor fits a ridge head for digits 5–9 using 20 labels per class. Recipient transfer conditions get no new labels. Calibrate on old-class training-pool inputs, disjoint unlabeled new-class inputs, or uniform synthetic noise, each with Gaussian perturbation pairs. The teacher already knows the new semantics. Two directions, 64/256 calibration budget, 528 rows including repeated comparator scores. One dataset, not independent datasets. Supervised controls receive the same 100 labels directly.

| Calibration | Ridge bridge | Paired response | Random recipient | Kernel distill |
|---|---:|---:|---:|---:|
| Old class | 53.48% | 53.97% | 51.33% | 45.96% |
| New unlabeled | 70.73% | 71.04% | 75.32% | 65.57% |
| Noise | 39.89% | 40.33% | 22.53% | 22.39% |

Teacher and supervised recipient ridge each 81.36%, raw RBF 95.24%, scratch 94.98%, fine-tune 92.15%. Paired response fails the frozen gate: CNN donor to MLP recipient at 256 old probes has 50.22% vs ridge 50.31% and random recipient 53.28%. Fit time is only head computation; zero in untimed control columns means not measured. The planned calibration mismatch metric was not separately recorded; teacher_mse is on the held-out query, as in the executable benchmark. No lifecycle conclusion.

### Exact equivalence

Let A be recipient calibration design including intercept, Z donor features, and donor affine head Y=Z C+1 b. Ridge stitch M=(A^T A+lambda P)^-1 A^T Z, with unpenalized intercept e0. Folding gives M C+e0 b. Direct logit ridge yields the same because (A^T A+lambda P)e0=A^T 1. Under the same regularization and invertible system this is exact, not true for arbitrary nonlinear heads. Verified by unit test and all 48 calibration cases. Ordinary folded ridge stitching is not distinct from linear logit distillation.

## 44: synthetic probes and recipient coverage

Fresh seeds. Same backbone and new-head protocol. Optimize 200 synthetic 8x8 inputs for 40 Adam steps against teacher logits with fixed smoothness/intensity priors. Candidate also maximizes recipient log-determinant feature covariance. No real calibration images used in synthetic methods; donor head was trained with labels. No private data or sample reconstruction. No recipient backbone update. 64 rows, 8 direction/split cases per method.

| Method | Mean accuracy | Teacher logit MSE | Effective rank | Mean probe+head ms |
|---|---:|---:|---:|---:|
| Uniform noise | 32.30% | .1267 | 3.68 | 3.99 |
| Teacher-only synthetic | 42.94% | .0972 | 3.24 | 137.55 |
| Recipient coverage | 47.17% | .0467 | 4.24 | 285.76 |
| Old calibration | 56.95% | .0347 | 3.32 | 3.32 |
| New unlabeled | 69.84% | .0159 | 4.09 | 3.26 |
| Teacher | 81.18% | 0 | — | not timed |
| Supervised ridge | 81.18% | .0236 | — | not timed |
| Raw RBF | 95.61% | .0257 | — | not timed |

Coverage improves teacher-only synthesis both directions (CNN donor 38.56 vs 32.34%, MLP donor 55.78 vs 53.55%), but loses to uniform noise in CNN->MLP (39.13%). Frozen gate fails. Better teacher fidelity and feature coverage do not ensure good classification. No end-to-end speed advantage.

## Reproduction

Install requirements. Run `python -m unittest test_bridge test_probes -v`, then `python run.py 5101` (repeat 5107, 5113, 5119); `python run_probe.py 5201` (repeat 5207, 5213, 5219). Run replay.py and replay_probe.py after regenerating exports or obtaining the companion bundle. Five focused tests passed. Two predetermined TorchScript exports independently reloaded (maximum discrepancy 2.55e-7, 2.28e-7). Both local freeze manifests verified after scoring. All 592 measurement rows included in aggregate CSVs; per-seed originals and binary exports, probes, environment and timings in companion ZIP. CSV aggregation uses pandas, individual seed outputs are preserved in bundle. Source and aggregate data hashes verified against local files before upload. Locally frozen, not externally preregistered; runs split by seed after timeouts without changing scored code. Full parent test suite not run. CPU, PyTorch 2.10.0+cpu, NumPy 2.3.5, sklearn 1.8.0.

Prior art: [Model Stitching](https://arxiv.org/abs/2106.07682), [Functional Latent Alignment](https://arxiv.org/abs/2505.20142), [Cross-LoRA](https://arxiv.org/abs/2508.05232), [Zero-Shot Knowledge Distillation](https://proceedings.mlr.press/v97/nayak19a.html), [DeepInversion](https://arxiv.org/abs/1912.08795). These pilots are not exact reproductions of those methods. Further real pretrained work requires compatible licensed weights, stronger adapter baselines and an independent test. Do not merge as positive evidence.
