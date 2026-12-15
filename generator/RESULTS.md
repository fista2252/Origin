# ORIGIN Generator

ORIGIN is a standalone generator for tabular classification and regression. It takes a labeled CSV, generates numeric weights for a ReLU network, and exports a model you can run independently with Python and NumPy. It ships with two training engines, a Windows desktop app, a command-line interface, and two ready-to-run models. The engines run locally on the CPU without an API or a gradient-descent training loop.

## Run the generator

- On Windows, open `Start_ORIGIN.cmd` in this directory. A new installation needs Python and dependencies. [Setup and commands](README.md)
- In the app, choose a labeled CSV, target column, task, engine, and model output folder. Fill in **Prediction CSV (optional)** to have the generated model score another CSV with the same named features. [Desktop controls](DESKTOP.md)
- Keep `model.json` and `weights.npz` together for model inspection, CLI prediction and donor reuse. Copy just `model.py` to use the exported network independently on a machine with NumPy. [CLI and model format](README.md)

The default engine accepts 8–1,500 training rows, up to 256 numeric inputs, and up to 20 classes. The CLI supports reusing existing model features when the downstream CSV uses the same feature names. The desktop app covers generation and immediate scoring. [Input formats and donor commands](README.md)

With the package open in a terminal, the following commands generate fresh digits weights and run the bundled model on held-out rows.

```powershell
python -m pip install -r requirements.txt
python origin.py train --engine opus --data benchmarks/digits_support.csv --target target --task classification --seed 1931 --out runs/digits
python models/digits/model.py --data benchmarks/digits_blind.csv --out digits_predictions.csv
```

## Packaged models, seed 1931

| Model | Labeled support | Held-out result | Parameters | `weights.npz` | Standalone `model.py` |
| --- | ---: | --- | ---: | ---: | ---: |
| [Digits, Opus](models/digits/model.py) | 1,000 images | 782 / 797 correct, **98.12%** | 47,635 | 297,470 B | 439,922 B |
| [Airfoil, ORIGIN](models/airfoil/model.py) | 1,133 measurements | **0.669 R²**, **3.769 dB RMSE** on 370 rows | 2,710 | 9,465 B | 23,790 B |

Digits used 100 labeled support images per class for ten classes. Airfoil used five aerodynamic inputs and held out all observations from 26 wind-tunnel conditions. The public Optdigits and Airfoil Self-Noise datasets, split row IDs, transformations and attribution are included. [Data and licenses](benchmarks/README.md)

## Comparison across three frozen splits

These are medians over seeds 1931, 8101, and 12907. The two packaged models above show one seed each. Build includes support-side model selection and generation or refit. The RBF and MLP refit column measures the final training pass with settings already chosen. Generator selection is part of the measured build and had no separately timed refit. Timings are from a warmed single CPU thread and exclude CSV I/O, process startup, and serialization.

| Method | Digits accuracy | Digits build / refit | Airfoil R² | Airfoil build / refit |
| --- | ---: | ---: | ---: | ---: |
| ORIGIN | 97.74% | 551 ms / — | 0.801 | 210 ms / — |
| Opus solver | 97.87% | 354 ms / — | 0.502 | 461 ms / — |
| Ridge | 93.10% | 7.1 ms / 0.9 ms | 0.349 | 3.5 ms / 0.4 ms |
| RBF kernel ridge | **98.87%** | 755 ms / 79.6 ms | 0.846 | 969 ms / 71.0 ms |
| PyTorch MLP | 97.62% | 8,719 ms / 1,168 ms | **0.878** | 20,816 ms / 2,182 ms |

Opus reduced digit build time and 128-row inference latency compared with ORIGIN. Tuned RBF led on digit accuracy and refit faster on both tasks. The MLP led on airfoil accuracy and fit the final model in about 2.2 seconds after tuning. ORIGIN’s median airfoil payload was 9.4 KiB. Full inference, size, and timing details are included with the replay script. The three splits share source rows across seeds and establish performance only for these datasets and protocols. [Full comparison and replay](REAL_RESULTS.md)

## Weight reuse with five labels per class

The three-split donor experiment reused outputs from a digit-class donor or a parity donor. Each helped against the ORIGIN scratch model on two of three splits. Scratch RBF won on all three, and donor reuse raised inference cost. The parity donor saw source examples from the downstream classes under parity labels. [Three-split transfer results](REAL_RESULTS.md#reusing-generated-weights)

The separate matched-control experiment trained the Opus donor on 500 images of digits 0–4 and passed 25 labels from digits 5–9 to each downstream model. The 13 support draws shared the same 421 held-out images. The learned donor router averaged **89.93%**, its scratch control **90.12%**, its calibrated random donor control **90.04%**, and raw RBF **90.85%**. The learned donor’s change versus scratch was −0.18 percentage points, with a 95% paired draw-bootstrap interval of −0.68 to +0.27 points. Median downstream builds took 5.27 ms with the donor ready, 99.70 ms including donor generation, and 2.00 ms for the scratch router. [Detailed methods, predictions and measurements](REUSE.md)

A source-selected follow-up used 12 support draws and a second fixed set of 232 held-out images. Source-only selection took 1.31 seconds for the learned donor recipe and assigned zero weight to the learned and random shifted donors, yielding the Fourier-only result of **90.48%** versus **87.07%** for raw RBF. The gain in that follow-up supports the fixed feature map on that holdout. The two fixed-holdout studies measure variation across support draws, and neither establishes a benefit from learned donor weights. [Follow-up measurements](reuse_results/followup.json)

## Release checks

A clean extraction regenerated both models from the benchmark CSVs. For each dataset, predictions matched byte for byte across the freshly generated model, the bundled manifest and weight file loaded through the CLI, and the bundled `model.py` copied into a separate folder. The Windows launcher generated new resistor weights and scored the example at 3, 9, and 15 V. All six CLI tests and the core generator checks passed. The optional TorchScript round-trip also passed and emitted PyTorch’s TorchScript deprecation warning.
