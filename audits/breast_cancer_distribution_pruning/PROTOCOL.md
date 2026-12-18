# Distribution-aware functional pruning on Breast Cancer Wisconsin (Diagnostic)

Status: exploratory, bounded CPU experiment. This is a pruning / function-approximation study, NOT strict H1 weight-only synthesis.

## Frozen design
- Public dataset: scikit-learn `load_breast_cancer` (569 rows, 30 features; local packaged copy).
- Split: stratified 70/30, random_state=6201. Fit StandardScaler on train only.
- Teachers: bias-free 30→64 ReLU layer, linear 64→2 head with bias; PyTorch Adam, full-batch cross entropy, lr=0.01, 250 updates; initialization seeds 6101, 6107, 6113; one CPU thread.
- Pruning budgets: 16 and 32 hidden units.
- Methods: (1) exact analytic isotropic-Gaussian ReLU Gram + greedy conditional-variance selection + readout refit; (2) 128 unlabeled training inputs, empirical feature Gram + same selection/refit (privileged real-calibration/data-free distillation comparator); (3) magnitude mask; (4) magnitude selection + analytic Gaussian readout refit.
- Scoring: held-out balanced accuracy and teacher-logit NMSE, where denominator is held-out teacher-logit variance. No test labels enter selection or fitting.
- Calibration subset: sampled without replacement from training inputs using RNG seed + 10000; no labels passed to pruning. Teacher logits on calibration inputs supply soft targets for the empirical-Gram readout fit.
- No hyperparameter search, no test-driven selection. Seeds, split, widths, budgets and methods fixed before execution. A separate pre-run Git commit/hash was not made; this is a recorded execution plan, not a cryptographically pre-registered protocol.

## Decision criteria
Exploratory signal only: compare mean held-out logit NMSE of empirical calibration vs analytic Gaussian at each budget across three initialization seeds. Do not claim confirmatory significance from n=3. Report all methods and every seed. This experiment cannot pass or fail H1.

## Interpretation boundary
Analytic Gaussian arm uses weights only after teacher training for pruning; teacher itself was trained on labeled target dataset. Empirical calibration uses unlabeled target-domain inputs and teacher outputs. Both are model compression/pruning. The latter is also data-free distillation with real calibration. Neither is target weight synthesis. No claims about pruning CNNs, arbitrary architectures, cross-task generation, or lifecycle cost.

## Reproduction
`python run.py` (requires numpy, scikit-learn, torch). One thread is forced. Raw observed measurements are in `results.json`.
