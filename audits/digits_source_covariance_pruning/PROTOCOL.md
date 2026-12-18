# Frozen protocol — source-distribution covariance pruning on digits
Status: bounded exploratory CPU study; pruning/function approximation only, NOT H1 or H2.

- Public dataset: scikit-learn load_digits (1,797 examples, 64 inputs, 10 classes).
- Split: stratified 75/25, random_state=7319. StandardScaler fit on training split only.
- Teacher: 64→96 bias-free linear, ReLU, 96→10 linear; Adam lr=0.01; 180 full-batch updates; seeds 731,733,739,743,751; one CPU thread.
- Budgets: 24 and 48 hidden units.
- Methods: exact isotropic-Gaussian ReLU Gram; empirical activation Gram on all unlabeled source training inputs; empirical Gram on deterministic 128-row source subset (RNG seed+9000).
- All use identical greedy conditional-variance selection and ridge-stabilized output reconstruction. No test input or label enters selection/fitting. No post-pruning fine-tuning.
- This is source-data-assisted pruning, not pure weight-only construction. The run preceded protocol commit; this is not cryptographic preregistration.
- Exploratory paired-seed comparison only; five seeds and one split do not support significance claims. This cannot pass/fail H1.
