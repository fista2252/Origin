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
