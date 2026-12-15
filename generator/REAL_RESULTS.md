# ORIGIN on real data

The same ORIGIN generator produced standalone ReLU weights for ten-class handwritten-digit recognition and wind-tunnel sound-pressure regression using labeled examples. Median blind scores were **97.74% accuracy** and **0.801 R²** over three frozen splits. The strongest tested controls reached **98.87%** with RBF kernel ridge on digits and **0.878 R²** with a PyTorch MLP on airfoil. No GPU or optimizer steps were used by ORIGIN.

## Blind scores and deployment

All table entries are medians over the three seeds. Build time includes model selection and final fitting or weight generation. Refit is the final fit using chosen settings for the explicit grid baselines. The two generators handle selection inside their fit call, so their entries show the full generation time in the build column. Inference is CPU model execution on 1 or 128 rows with weights already loaded. Size is the compressed numeric payload and excludes source code and metadata.

| Digits method | Accuracy | Build ms | Refit ms | Inference 1 / 128 rows ms | Payload KiB |
|---|---:|---:|---:|---:|---:|
| ORIGIN | 97.74% | 551 | — | 0.341 / 11.440 | 427.9 |
| Claude Opus 5.5 solver | 97.87% | 354 | — | 0.034 / 0.518 | 290.5 |
| Ridge | 93.10% | 7.1 | 0.9 | 0.004 / 0.015 | 5.0 |
| RBF kernel ridge | **98.87%** | 755 | 79.6 | 0.050 / 5.348 | 158.3 |
| PyTorch MLP | 97.62% | 8,719 | 1,168 | 0.020 / 0.136 | 96.1 |

| Airfoil method | R² | RMSE dB | Build ms | Refit ms | Inference 1 / 128 rows ms | Payload KiB |
|---|---:|---:|---:|---:|---:|---:|
| ORIGIN | 0.801 | 3.176 | 210 | — | 0.021 / 0.135 | 9.4 |
| Claude Opus 5.5 solver | 0.502 | 4.623 | 461 | — | 0.031 / 0.187 | 35.8 |
| Ridge | 0.349 | 5.487 | 3.5 | 0.4 | 0.008 / 0.009 | 0.4 |
| RBF kernel ridge | 0.846 | 2.791 | 969 | 71.0 | 0.023 / 2.297 | 14.5 |
| PyTorch MLP | **0.878** | **2.483** | 20,816 | 2,182 | 0.016 / 0.096 | 64.4 |

ORIGIN generated its airfoil models in about 0.21 seconds including selection and shipped 9.4 KiB of compressed weights at the median. Its digit model used a dense approximation of a radial kernel on all three splits, with a 5.9 MiB uncompressed payload and the highest 128-row latency among these digit methods. Exact RBF was the faster model to refit on both tasks once settings had been selected.

## Reusing generated weights

For a downstream digit classifier on classes 5–9, each run used five target labels per class. A donor trained on classes 0–4 used 500 source rows. A second donor used 900 separate rows labeled with digit parity and therefore included source examples from classes 5–9. The two methods appended the frozen donor's output scores to the original input. Source rows were disjoint from all downstream support and test rows in their respective trials.

| Method | Seed 1931 | Seed 8101 | Seed 12907 | Median accuracy | Median paired change vs ORIGIN scratch |
|---|---:|---:|---:|---:|---:|
| ORIGIN from scratch | 84.56% | 74.82% | 86.22% | 84.56% | — |
| ORIGIN + disjoint-class donor | 84.09% | 76.96% | 87.65% | 84.09% | +1.43 pp |
| ORIGIN + parity donor | 86.70% | 78.86% | 83.85% | 83.85% | +2.14 pp |
| RBF kernel ridge from scratch | **91.69%** | **80.52%** | **89.07%** | **89.07%** | +5.70 pp |

Both donors helped on two of three splits, while tuned scratch RBF scored higher on every split. Each donor also increased the median 128-row prediction time from 1.82 ms to 8.98 ms or 10.41 ms. Head generation took 12.0 ms and 13.1 ms at the median, plus one-time donor builds of 200 ms and 406 ms. These results establish that generated weights can be reused as features and show a mixed accuracy effect at this sample size.

## Method and reproducibility

- The fixed seeds were 1931, 8101 and 12907. Each digit split fit from 1,000 support rows and scored the other 797. Every split used 100 support rows per class. The 1,797 original digit images have distinct pixel vectors.
- Airfoil held out 26 of 106 wind-tunnel conditions per split. A condition is its angle of attack, chord length and free-stream velocity shared across frequency bands. The support rows numbered 1,133, 1,137 and 1,151. The held-out rows numbered 370, 366 and 352. All methods received the same five inputs, with fixed log₁₀ transformations for frequency and displacement thickness. The external controls tuned on whole held-out conditions within support. The two generators used their native support-only selection procedure.
- Ridge, RBF kernel ridge and the MLP selected settings using only support-side validation, then fit all support rows. Ridge scanned six regularization values. RBF scanned 32 combinations of bandwidth, regularization and scaling. The MLP used two ReLU hidden layers, AdamW, two widths, two decay settings and two training checkpoints. The MLP's trained weights were folded into a standalone NumPy forward pass for timing. Few-shot scratch RBF used four support rows per class for selection training and one per class for validation before refitting all 25.
- In the paired metrics, `n_train` and `n_validation` record the shared external split sizes. The generators each received all `n_support` rows and used their own internal selection. For instance, ORIGIN recorded its internal holdout count under `fit_detail.validation_examples`, and the Opus solver used leave-one-out scoring.
- Timing used a warmed Windows desktop with an Intel Core i7-6700K and one CPU thread for BLAS and PyTorch. The paired ORIGIN, Opus and RBF runs shared one process. Ridge, the PyTorch MLP and donor runs were measured in separate sessions. CSV I/O, process startup and serialization are outside build and inference timing. Three repeated splits share source samples across seeds and are too few to establish reliability on new datasets.

Run from this directory with NumPy and SciPy installed. The baseline pass also needs PyTorch.

```text
python evaluate_real.py --prepare
python evaluate_real.py --paired
python evaluate_real.py --baselines-only
python evaluate_real.py --transfer-only
```

[Data attribution and CSV index](benchmarks/README.md) · [Frozen row IDs and source hashes](benchmarks/splits.json) · [Paired generator and RBF measurements](benchmarks/metrics_paired.json) · [Ridge and PyTorch measurements](benchmarks/metrics_baselines.json) · [Donor measurements](benchmarks/metrics_transfer.json)
