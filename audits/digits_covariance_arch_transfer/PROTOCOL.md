# Frozen protocol — digits covariance transfer to a second architecture/split

Status: confirmatory replication of a narrow **pruning/function-approximation** claim, not H1/H2.

## Question
Does empirical source-input activation covariance improve hidden-unit subset selection over the exact isotropic-Gaussian ReLU kernel when transferred to a different hidden width and a fresh train/test split?

## Freeze
- Dataset: scikit-learn `load_digits` (public built-in benchmark).
- Split: stratified 75/25, `random_state=20261217`; fit StandardScaler on training rows only.
- Architecture: bias-free hidden linear 64→48, ReLU, linear 48→10 with output bias.
- Teacher seeds: 8117, 8123, 8129.
- Training: full-batch Adam, learning rate 0.01, 150 updates, cross-entropy.
- CPU: one Torch thread.
- Hidden-unit budgets: 12 and 24.
- Selection methods: exact isotropic-Gaussian ReLU Gram greedy; empirical activation Gram using all unlabeled source training rows; empirical Gram using a deterministic 128-row source subset (RNG seed+500); random subset; descending hidden-weight row norm.
- Readout reconstruction: for every selected subset, fit the same ridge-stabilized linear readout against teacher logits on all source training inputs. This is teacher-output distillation/readout reconstruction, not pure weight-only pruning. No target/test inputs or labels are used for selection or fitting.
- Primary metric: held-out teacher-logit NMSE, normalized by variance of teacher logits.
- Secondary metric: held-out classification accuracy.
- Per-seed results retained. No significance claim with three seeds.
- Decision criterion: empirical full-source method is considered directionally replicated only if its mean NMSE is below isotropic at both budgets and it wins on at least 2/3 seeds at each budget. This is a narrow method-transfer criterion, not H1.

## Interpretation boundary
This experiment cannot establish weight-only synthesis, adaptation-free new-model construction, H1, H2, architecture generalization beyond this one width change, or broad dataset generalization. The generator is not synthesizing a complete unseen target from a population of checkpoint weights. It is pruning existing trained teachers and fitting their readouts from source inputs and teacher logits.

## Reproduction
Run `python audits/digits_covariance_arch_transfer/run.py` in an environment with Python, NumPy, PyTorch, scikit-learn. The script emits exact JSON. The protocol was committed before the confirmatory seeds were scored.
