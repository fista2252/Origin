# ORIGIN — checkpoint tomography

15 December 2026. Review-only proof of principle, not original H1 or a novel theorem. Can multiple regularized checkpoint heads encode the training sufficient statistics needed to generate a different model without training examples?

## Algebra

For a frozen feature matrix Z and labels Y, let G=Z^T Z/n, B=Z^T Y/n. An exact ridge head W_i with known diagonal penalty D_i satisfies (G+D_i)W_i=B. Subtract the anchor equation: G(W_i-W_0)=D_0 W_0-D_i W_i. Concatenate differences X and right-hand sides R. If X has full row rank, G=R X^+ is uniquely determined; B=(G+D_0)W_0. A pruned head for retained features S and new positive scalar penalty lambda is (G_SS+lambda I)^-1 B_S. This equals direct fitting to the original data in exact arithmetic under the stated conditions. Rank deficiency permits multiple Gram matrices; no universal recovery guarantee. Implementation uses an SVD cutoff, symmetry and PSD projection; finite precision can alter rank.

## Results

Nine independently trained 32-unit ReLU feature maps across scikit-learn digits (multiclass), breast cancer (binary benchmark) and diabetes (regression), three splits each. 33 coordinates including bias. 1,080 pruned-head observations and 180 recovery observations. Compare isotropic ridge paths to known random diagonal penalties at matched checkpoint counts, 64-bit or rounded 32-bit checkpoint weights. No raw training examples enter recover/compile; reference fits use the same original feature/label matrix. New heads retain 8,16,24 hidden units plus bias and use regularization .03 or .3.

| 34 checkpoints, float64 | Median relative prediction MSE | Worst relative prediction MSE |
|---|---:|---:|
| Isotropic | .002654 | 2.672585 |
| Diagonal | 6.02e-29 | 6.76e-26 |

Diagonal 34-checkpoint float32 median 6.42e-14; worst 1.84e-11. All 54/54 double and 54/54 float32 prediction cases pass the 1e-8 threshold and beat the masked anchor by prediction discrepancy. Full Gram recovery succeeded in six of nine maps (rank 33; relative error <=1.25e-13); all three diabetes maps had rank 32 and ~8% Gram relative error despite matching pruned predictions. Thus the full-statistics result is conditional, not universal. The centered constant coordinate is a plausible reason for the missing direction; not separately ablated. At 16 diagonal checkpoints, double median error .2544; the small-bank methods are unreliable.

| Dataset | Direct ridge and recovered score (mean) | Masked anchor |
|---|---:|---:|
| Digits balanced accuracy | 86.45% | 77.48% |
| Cancer balanced accuracy | 96.09% | 88.56% |
| Diabetes NMSE (lower better) | .5080 | .8867 |

These are benchmark scores, not clinical claims. The comparison is exact pruned ridge, not fully retrained deep networks. No new labels/knowledge or deep feature generation. The source family is deliberately designed on the same data and shared representation, with penalty metadata. This is not a general technique for arbitrary public checkpoints. If source statistics remain available, storing G and B directly is usually preferable. Median recovery .854 ms (full double diagonal), median pruned build .0297 ms; median 34 source head solves .806 ms across recorded banks, excluding feature fitting and source data statistics. No amortized or complete lifecycle advantage established.

Three focused tests passed; three predetermined NPZ models reloaded in a separate process with maximum discrepancy <=3.34e-16. Frozen hashes match. Run `python -m pip install -r requirements.txt`, `python -m unittest test_tomography -v`, `python run.py`, `python replay.py`. Raw rows and recovery records are included; binary exports/probes in companion ZIP. CPU, Python 3.13, NumPy 2.3.5, scikit-learn 1.8.0, PyTorch 2.10.0. Locally frozen, not publicly preregistered. Full parent repo tests not run. Review rank cutoff, noise robustness, target exposure, storage cost and applicability before any merge.
