# ORIGIN — experiments 16–18: training trajectory information

Review-only branch, 15 December 2026. Original H1 remains unproven. Restricted H5 forecasting fails its gate. Exact reconstruction is demonstrated only with intentionally informative observations of a quadratic head. This is established inverse-optimization/secant algebra, not a new theorem. See the [research queue](RESEARCH_QUEUE.md).

## Numerical correction and evidence accounting

The initial 16/17 run used a near-zero standard-deviation floor, causing extreme out-of-sample standardized digits pixels. Its scores, especially digits forecasts, are unreliable. Original source: run_original.py; original outputs are preserved in original_run/ in the companion archive. A fresh-seed repeat clips standardized inputs to [-8,8] using training-only mean and scale (REPEAT_PROTOCOL.md). No changes to algorithms or gates. A timed-out repeat completed inversion but not forecasting; forecast was rerun with the same fixed seeds. Local protocols frozen before each scored run; not external preregistrations. Corrected 3,456 inversion rows +576 recovery rows +864 forecasts +3,240 active rows +540 active recovery rows =8,676 measurements; all five CSVs uploaded with exact Git blob hashes. Another 4,896 original rows are archived, not counted as valid evidence. Many measurements share the same learned map, path or query set, and are not independent replications.

## 16 — Ordinary gradient-descent checkpoints

For a frozen feature matrix Z, let G=Z^T Z/n, B=Z^T Y/n. For a deterministic quadratic ridge head, d_t=w_(t+1)-w_t satisfies G d_t=-(d_(t+1)-d_t)/eta-lambda d_t. Estimate Gram action from observed directions using SVD; compare symmetric PSD projection and PSD Nyström completion. First zero-init update identifies B in exact full-batch GD. Minibatches violate the common-objective secant equation. Three sklearn datasets, three splits, independently trained 32-unit ReLU features. New pruned models retain 8/16/24 hidden units plus bias, ridge .03/.3.

64 full-batch updates, 54 cases per condition:

| Method / starts / precision | Median relative prediction MSE | Passes at frozen cutoff |
|---|---:|---:|
| Nyström, 1, double | .0003162324 | 18/54 (<1e-6) |
| Symmetric, 1, double | .0007459795 | 18/54 (<1e-6) |
| Nyström, 1, float32 | .008721489 | 18/54 (<1e-4) |
| Symmetric, 1, float32 | .006360388 | 18/54 (<1e-4) |
| Nyström, 4, double | 8.094488e-7 | 30/54 (<1e-6) |
| Nyström, 4, float32 | .0005914747 | 21/54 (<1e-4) |

Single-trajectory primary gate fails. 128-step 4-start double Nyström passes 34/54 at 1e-6. Minibatch 64, 128 updates: zero passes at 1e-6 in every method/precision/start configuration. Numerical rank alone is insufficient under noise. Full-batch acquisition is simulated using precomputed Gram statistics, not measured general deep-network gradient cost.

## 17 — Forecast nonlinear weights from other trajectories

24 independently initialized 3,169-parameter two-hidden-layer models; digits even/odd, cancer benchmark and diabetes regression; full-batch and minibatch Adam; four seeds each. Predict 2x/4x horizons from 40/80 early updates. Nine methods, 96 cases. No target data or updates after early cutoff; same early trajectory and equal three-donor count for source banks. Not strict H1, since a target anchor is given. Source splits overlap within datasets.

| Method | Mean query NMSE | Median forecast ms |
|---|---:|---:|
| Hold | .270194 | .034946 |
| Shuffled donor | .270394 | .415534 |
| Actual continuation | .316899 | 111.204782 |
| Other-domain donors | .404734 | .240381 |
| Mixed donors | .428437 | .250173 |
| Homogeneous donors | .543106 | .260442 |
| AR | .596871 | .443091 |
| Damped | 3.204028 | .051087 |
| Linear | 40.307119 | .028284 |

Mixed loses to hold in all six dataset/batch groups (and 96/96 paired cases), fails gate. It beats homogeneous in three groups but that is not enough. Hold's overall lower loss than continuation is driven by diabetes overfitting; continuation wins on digits and cancer. No tuned early-stopping reference or complete cost advantage. Three preselected NPZ forecast exports reload with zero prediction discrepancy on saved standardized inputs (not raw features). Replay verifies executability, not quality.

## 18 — Active checkpoint probes

Choose head perturbations at source-acquisition time, observe one step relative to a zero-init update, infer Gram action. Orthogonal, coordinate, random directions; 2/4/8/16/34 gradient-call budgets, 2 precisions, two batch regimes, 9 learned maps, six pruned objectives. At 34 full-batch calls all three designs pass 54/54 double and 54/54 float32. Orthogonal median relative prediction MSE 2.939094e-30 double, 1.201902e-13 float32. Worst random float32 1.270885e-7. Multiclass digits (10 output columns) needs only 8 calls for 18/18 double passes, whereas scalar diabetes needs more directions; cancer at 16 calls passes 4/18. Orthogonal minibatch 34 calls median .195359, worst 1.604003, zero passes at 1e-6. Direct storage of G/B is smaller at 34 calls: double-precision digits 11,352 vs 179,520 bytes, cancer 9,240 vs 35,904, diabetes 8,976 vs 17,952. Known metadata, designed observations, and shared frozen representations make this a limited positive result, not general checkpoint inversion. Acquisition simulates steps using precomputed G/B; no actual training-time savings demonstrated. Does not recover individual training examples.

## Reproduce

Python 3.13; NumPy 2.3.5, scikit-learn 1.8.0, PyTorch 2.10.0 CPU. Use a fresh directory to avoid overwriting evidence:
```sh
python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 python -m unittest test_trajectory test_active -v
python run.py
python run_active.py
python replay.py
```
Seven focused tests pass, three fresh-process replays pass. Full parent repo suite not run. FREEZE.sha256 records initial run.py bytes, now run_original.py; REPEAT.sha256 and ACTIVE.sha256 record repeat and active sources. All corrected full-precision numerical rows and tested source are in this branch. Original failed-run rows, exact binary models, probes, logs and summaries are in companion ZIP (or regenerate with code). No merge recommendation before independent review.
