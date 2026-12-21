# ORIGIN Experiment 56 — Donor Library Scaling

Question:
Does increasing the frozen donor library from 16 to 32 to 64
improve transfer performance on new CIFAR-10 binary tasks?

Dataset: CIFAR-10
Seeds: 0, 1, 2
Donor sizes: 16, 32, 64

The original Experiment 55 evaluation code and target tasks are
preserved. The donor-task generator is extended for larger banks.

This is a donor-library scaling experiment.
It is not evidence of atom discovery or universal weight synthesis.

Limitations:
- One dataset.
- One CNN architecture family.
- Three seeds.
- Additional donors use tasks derived from CIFAR-10 labels.
- Pixel-permuted controls are not independent-domain controls.

## Results (all 1,320 rows per donor size; mean AUC over 3 seeds)

| Task | Method | 16 | 32 | 64 |
|---|---|---|---|---|
| Known classes, 32 labels | dense_logit | 0.964 | 0.970 | 0.970 |
| | compiler (3 donors) | 0.941 | 0.940 | 0.923 |
| | rand_dense | 0.772 | 0.799 | 0.804 |
| | scratch | 0.854 | 0.855 | 0.855 |
| Unseen classes, 32 labels | dense_logit | 0.894 | 0.902 | 0.900 |
| | compiler (3 donors) | 0.861 | 0.841 | 0.836 |
| | rand_dense | 0.704 | 0.724 | 0.735 |
| | scratch | 0.808 | 0.808 | 0.808 |
| Unseen classes, 128 labels | dense_logit | 0.925 | 0.933 | 0.935 |
| | feat_probe | 0.937 | 0.939 | 0.940 |
| | finetune | 0.918 | 0.918 | 0.917 |

Reading:
- Gains stop at about 32 donors; 32 → 64 changes dense_logit by at most 0.002.
- The trained library still beats scratch (+0.09–0.12 at 32 labels) and random donors (about +0.165).
- Random and unrelated donors keep rising with library size, so part of the scaling gain is extra feature width, not donor knowledge.
- Sparse 3-donor selection gets worse as the library grows (more candidates, few labels).
- More donors of the same kind do not help; a test of heterogeneous libraries is the next step.

Files: `results_d16.csv` (run before donor-uniqueness fix 829a29d), `results_d32_protocolfix.csv`, `results_d64.csv` (Kaggle 2× T4; `kaggle/exp56_d64.py`). The d64 seed-1 shard ran before the memory fix (chunked compiler candidates, b27a62c), which gives identical selections. The GPU 1 log ends in a validation error that was a false alarm (it counted seed 1 rows already in the resumed file); `run.py` now validates only its own seeds.
