# Exploratory result: distribution-aware pruning on breast-cancer tabular data

## Result
CPU run completed in the analysis runtime with PyTorch 2.10.0+cpu, NumPy 2.3.5, scikit-learn 1.8.0, SciPy 1.17.0, Python 3.13.5; one thread. Three teachers trained for 250 full-batch Adam updates each. Teacher held-out balanced accuracy: seed 6101 0.953198; 6107 0.953198; 6113 0.942246 (mean 0.949547).

Mean across three initialization seeds:

| Units | Method | Balanced accuracy | Teacher-logit NMSE |
|---:|---|---:|---:|
| 16 | Analytic Gaussian | 0.952151 | 0.002039 |
| 16 | Unlabeled calibration | 0.950594 | 0.001447 |
| 16 | Magnitude + Gaussian refit | 0.951105 | 0.010395 |
| 16 | Magnitude mask | 0.931391 | 0.322076 |
| 32 | Analytic Gaussian | 0.946943 | 0.000349 |
| 32 | Unlabeled calibration | 0.953198 | 0.000371 |
| 32 | Magnitude + Gaussian refit | 0.946943 | 0.001051 |
| 32 | Magnitude mask | 0.951640 | 0.053248 |

Empirical calibration improves mean logit NMSE over analytic Gaussian at 16 units (0.001447 vs 0.002039), but is marginally worse at 32 (0.000371 vs 0.000349). Accuracy differences are small and not monotonic. With only three initialization seeds on one fixed data split, no inferential significance is claimed.

## Interpretation
This supports a narrow, dataset-specific observation: a 128-row unlabeled calibration sample can slightly improve the functional readout approximation at the aggressive 16-unit budget, but not at 32. It does not show a robust general advantage. Analytic Gaussian pruning is already very strong on this shallow MLP. Magnitude masking is substantially worse in logit fidelity; readout refitting repairs much of that damage.

The empirical arm is privileged real-calibration/data-free distillation: it uses target-domain training inputs and teacher logits. The analytic arm is a weight-derived Gaussian function metric. Both operate on an already trained target teacher and remove hidden units. This is pruning/compression, not H1 or H2 weight synthesis.

## Limitations
One small tabular dataset; one fixed train/test split; three teacher initialization seeds; one architecture; two compression budgets; no multiple independent data splits; no lifecycle cost accounting; no independent clean-checkout replay yet. Protocol parameters were fixed before scoring in the execution plan, but no separate pre-run commit hash was made. The standalone script and tests are committed for reproduction; they were not run from a clean checkout in this cycle.

## Decision
Do not scale this as a new ORIGIN generation method. Keep the result as a bounded pruning observation. A future confirmatory test would need multiple dataset splits and another architecture, with calibration budget and total cost matched. H1 remains unsupported and unchanged.
