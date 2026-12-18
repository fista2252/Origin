# ORIGIN — checkpoint transport and spatial operator pilot

15 December 2026. Review-only research branch. Restricted test of original H1/H2 using weights and metadata at synthesis time, without target examples or target optimizer steps. See frozen PROTOCOL.md and LOCAL_PROTOCOL.md. The second experiment was designed after inspecting the first, then frozen on fresh split seeds and swapped digit labels.

**Decision: H1 fails in both tests.** Heterogeneous auxiliary weights help relative to interpolation, but not relative to homogeneous auxiliaries. The structured method improves a known geometric baseline using related checkpoints, not heterogeneous ones. This is not a novel universal algorithm or proof of cross-modal generation.

## 1. Global residual transport

Ten binary digit tasks (labels 0–4), four stratified splits, two fixed feature architectures (65 trained affine coefficients or 129 trained head coefficients plus 64 fixed random ReLU features, 4,289 total numeric scalars), three test angles, nine methods, 2,160 measured rows. Source target checkpoints at -60, 0, +60 degrees; auxiliaries have additional checkpoints at -30,+30,+90. No target checkpoint at evaluation angle is supplied to the generator. Homogeneous bank: ten digit pairs from labels 5–9. Heterogeneous bank: five of those pairs plus five synthetic waveform pairs using the same reshaped sensor layout. Equal bank task counts; same target anchor exposure.

Primary means across 160 task/angle/architecture/split cases:

| Method | Balanced accuracy | NMSE |
| --- | ---: | ---: |
| Target-trained ridge | 99.82% | .05983 |
| Known inverse warp | 96.97% | .27958 |
| Homogeneous transport | 94.01% | .29829 |
| Heterogeneous transport | 93.25% | .30528 |
| Waveform-only transport | 92.29% | .33584 |
| Interpolation | 86.28% | .41961 |
| Shuffled residuals | 85.56% | .45259 |
| Norm-matched random weights | 83.33% | .48930 |
| Nearest checkpoint | 79.39% | .61149 |

Mixed bank improves on interpolation by 6.97 percentage points but loses to homogeneous by 0.75 points. It also loses to the privileged geometry baseline on accuracy and to conventional ridge. +90 extrapolation stress: mixed 86.05%, homogeneous 89.12%, interpolation 86.21%, geometry 99.80%. Exact 90-degree pixel rotation makes geometry especially strong.

## 2. Spatial correction

New seeds 2201/2207/2213/2217, target labels 5–9, auxiliary labels 0–4, affine architecture only. Fit a shared 3x3 weight-space stencil, then local deviations shrunk toward the pooled estimate. The bias is corrected by a global map. All residual methods receive the known inverse-warp head as an anchor. 1,320 rows, 80 primary cases.

| Method | Balanced accuracy | NMSE |
| --- | ---: | ---: |
| Target-trained ridge | 99.33% | .07790 |
| Local homogeneous | 98.73% | .13628 |
| Global homogeneous | 97.99% | .20424 |
| Geometry alone | 97.60% | .25489 |
| Local heterogeneous | 94.91% | .36737 |
| Local wave-only | 92.51% | .41370 |
| Global heterogeneous | 90.65% | .37829 |
| Local shuffled | 89.84% | .42988 |
| Global wave-only | 88.92% | .39927 |
| Interpolation | 86.75% | .46993 |
| Local random | 79.58% | .64960 |

Local homogeneous gains 1.13 accuracy points over geometry and reduces mean NMSE by 46.5%; split-level gains in all four splits, strict task-case wins 40/80. Mixed loses 3.82 points to homogeneous. At +90 all geometry-based methods equal the conventional reference to reported precision because the transform is a permutation.

## 3. Mathematical limit

Let A contain auxiliary checkpoint rows and R=AT their residuals under an unknown shared linear operator T. The minimum-norm estimate predicts q A^+ R = q A^+ A T. It recovers qT exactly in the unregularized case if q belongs to row(A). Otherwise there exist multiple operators agreeing on every observed row but disagreeing on q: choose v orthogonal to row(A) with qv nonzero, and perturb T by v u^T. Thus arbitrary diversity is not sufficient: the source span or structural prior must cover the relevant directions. This is elementary linear algebra, not a new theorem.

In 200 numerical observations (20 random operators per rank and two query conditions), arbitrary-query median relative MSE at ranks 2,4,8,16,32 was .9414,.8817,.7547,.5033,6.58e-15; in-span error near 1e-20 to 1e-18. Ridge makes recovery approximate. The rank experiment does not establish that rank alone caused the real-data results.

## Reproduce

Python 3.13; NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0. From this directory in a working copy:
```sh
python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 python -m unittest test_transport test_local -v
python run.py
python run_local.py
python replay.py
```
Seven focused tests passed locally. Two predetermined primary exports reloaded in a fresh process with zero discrepancy. Binary exports, probes, timing metadata and raw numerical rank checks are in the separate complete downloadable research bundle; the branch includes all 3,480 measured benchmark rows (CSV line endings normalized), full implementation, tests, protocols, and summaries. Running run.py reconstructs the rank checks, timing metadata and standalone artifacts. First run 9.05 s CPU; median joint construction time 1.90 ms for ten target heads across seven checkpoint-only methods. Not a full lifecycle benchmark; full parent repo test suite not run.

## Deviations, limitations and review

- Locally frozen, not publicly preregistered. Reference fits were computed during source preparation instead of after construction, but kept in a separate dictionary never supplied to construction. API-level separation, not cryptographic isolation.
- The frozen local test incorrectly asserted recovery of arbitrary bias directions outside the source span. It failed; original is preserved as `frozen_original_test_local.py` (renamed from `test_local_frozen.py` so CI does not run the known-wrong assertion; bytes unchanged). The corrected test verifies spatial recovery, bias failure outside the span, and in-span recovery. Scored algorithm and results were not changed. LOCAL_FREEZE.sha256 records the original test bytes under its original name.
- Fixed shared feature basis, trained ridge heads only; source models have not independently learned hidden representations. The affine case generates all 65 trainable coefficients. This is domain-condition synthesis using known target semantics and anchor checkpoints, not unseen-concept learning or unrestricted complete network synthesis.
- Synthetic waveform proxy, not real audio; repeated splits reuse the same digit dataset and overlapping task data. No independent dataset or significance claim. Random controls use norm-matched Gaussian checkpoint vectors, not random network initializations. Known geometry is privileged metadata. Easy near-ceiling binary tasks and small parameter counts do not pass V1 scale, breadth or lifecycle gates.
- Do not merge automatically. H1 and unrestricted H2 remain unsupported; the useful restricted finding is structured, related-source transfer. Future experiments should target genuinely learned representations, task-relevant source coverage and realistic adapter baselines.
