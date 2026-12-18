# Experiments 45–46 — exact compilation and weight-only circuit selection

Local frozen CPU pilot, 15 December 2026. Four independent training split seeds (6101,6107,6113,6119) on sklearn digits; 8 independently trained networks (bias-free hidden ReLU MLP with width 128, shallow 6-filter CNN with zero padding and 2x2 average pooling). Not a strict H1 test: the teacher has learned the target labels. 144 comparison rows. All five frozen SHA256 entries verified after evaluation, three focused software tests pass, two predetermined NPZ exports replay to <=8.89e-15 maximum logit difference. No full parent suite.

## 45 exact conversion

Unroll convolution into a matrix of local receptive-field rows, preserve ReLU, fold average pooling into the linear readout. The CNN and resulting dense one-hidden-layer ReLU network agree on all four held-out splits; maximum discrepancy 2.487e-14. This is an exact architectural identity, not learned transfer or novelty. Original CNN 1,024 stored parameters; dense representation 28,426, 6,754 nonzero. It loses parameter-sharing efficiency. Exact conversion is only implemented for the stated architecture.

## 46 analytic pruning and readout reconstruction

For zero-bias ReLU units and standard isotropic Gaussian x, E[relu(w_i^T x)relu(w_j^T x)] = ||w_i|| ||w_j|| [sin(theta)+(pi-theta)cos(theta)]/(2pi). This is the known arc-cosine kernel. Use this Gram matrix and greedy conditional variance reduction, then a tiny ridge refit of output weights on the selected subset, with teacher bias unchanged. No real inputs, labels or sampled probes enter the analytic compression. Real-data calibration is a privileged comparator.

Mean across four split seeds at width 32:

| Architecture/method | Balanced accuracy | Query logit NMSE |
|---|---:|---:|
| MLP teacher (128 units) | 96.77% | 0 |
| MLP magnitude refit | 93.59% | .069216 |
| MLP random refit | 93.82% | .072653 |
| MLP uniform noise | 95.79% | .027321 |
| MLP analytic | 96.30% | .017791 |
| MLP real calibration | 96.35% | .002844 |
| CNN teacher (384 unrolled units) | 95.97% | 0 |
| CNN magnitude refit | 54.82% | .635523 |
| CNN random refit | 62.67% | .467121 |
| CNN uniform noise | 76.78% | .256794 |
| CNN analytic | 84.01% | .236165 |
| CNN real calibration | 93.88% | .025481 |

Analytic improves on magnitude and noise in both architectures by mean logit NMSE, but fails the frozen quality retention gate for the CNN (chance-adjusted accuracy retention about 86.1%, required >=95%). Therefore overall gate FAILED. MLP retains 96.30/96.77 accuracy with 2,378 vs 9,482 numeric scalars, about 4x smaller. CNN's 32-unit compressed dense model still has 2,378 vs original 1,024 parameters; do not advertise CNN compression. The analytic Gram is computed before fit timers, so timing is not end-to-end. One dataset, shallow architectures, repeated split seeds, no scientific novelty or new semantics.

Full raw rows, source, freeze hashes, split records and two standalone exports with probes are in ORIGIN_Circuit_45_46.zip provided in chat. The report is a review summary. Exact executable evidence in this branch will be identified by uploaded files; do not assume binary exports or full raw data are included unless verified. Next: test a justified distribution-aware functional metric on a different dataset with strong pruning/distillation controls before any scaling. See CODEX_HANDOFF.md for the full research direction.
