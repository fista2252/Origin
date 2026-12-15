# ORIGIN model catalog

These files are runnable exports from the experiments. The measurements refer to the cited splits and workloads. Use the [reproduction guide](REPRODUCE.md) for commands and the [research journey](JOURNEY.md) for comparisons with the relevant controls.

## Portable CSV models

| Export | Task and inputs | Outputs and recorded setting |
| --- | --- | --- |
| [Digits](../generator/models/digits/model.py) · [Metadata](../generator/models/digits/model.json) · [Weights](../generator/models/digits/weights.npz) | Opus solver. 64 row-major 8×8 pixel values in 0–16, with the feature names given in metadata. | One of the original ten digit labels. Packaged model uses support split 1931. |
| [Airfoil](../generator/models/airfoil/model.py) · [Metadata](../generator/models/airfoil/model.json) · [Weights](../generator/models/airfoil/weights.npz) | Default ORIGIN. Five inputs as represented in the benchmark CSV, including fixed log₁₀ frequency and displacement-thickness transforms. | Predicted scaled sound pressure in dB. Packaged model uses support split 1931. |
| [Resistor CSV](../generator/examples/resistor_train.csv) | Build a new model in the utility from current in amperes. | Ideal voltage for a 12 Ω resistor. [Training and inference example](../generator/README.md#get-started) |

A generated directory contains `model.py` with embedded weights and NumPy-only inference, plus `model.json` and `weights.npz` for metadata, CLI prediction, and donor reuse. Standalone CSV inference resolves features by name. As a Python module, `predict` accepts rows in `input_columns` order. For classifiers, `predict_scores` returns raw, uncalibrated scores in `classes` order. An optional PyTorch script accepts a generated model directory and emits TorchScript with raw numeric outputs. [PyTorch exporter](../generator/export_torch.py) · [CLI and format](../generator/README.md) · [Data fields and attribution](../generator/benchmarks/README.md)

The default solver includes affine, projected ReLU, approximate radial, and univariate spline candidates. Opus uses supervised hinge construction and ridge readout. Both run locally. The typical shapes and timing tradeoff depend on the selected model family. [Engine internals](../generator/engine_notes.md) · [Paired benchmark](../generator/REAL_RESULTS.md)

## Scalar, vision, image, motion, and language exports

| Study | Packaged model | Contract and usage |
| --- | --- | --- |
| Original compiler | [Weights](../lab/work/compiler/test/example_weights.npz) | Four numeric coordinates per row → scalar prediction. NumPy loader and replay inputs in the [compiler lane](../lab/work/compiler/REPORT.md). |
| Learned shrinkage | [Legendre generated weights](../lab/work/meta/polynomial_test_generated.npz), [MLP generated weights](../lab/work/meta/mlp_test_generated.npz) | Four numeric coordinates per row → scalar prediction. The artifacts cover held-out task heads; the lane also supplies fitted upstream checkpoints and an [inference module](../lab/work/meta/inference.py). [Learned shrinkage](../lab/work/meta/README.md) |
| Adaptive compiler | [Mixed-wave weights](../lab/work/adaptive/standalone/weights.npz) | Four numeric coordinates per row → scalar prediction. [Replay](../lab/demo.py) compares 1,024 outputs to saved predictions and clean targets. |
| Sparse-index transfer | [Standalone archive](../lab/work/transfer/standalone_example.zip) | Saved pair/triple arctan models, NumPy inference, and example replay arrays. [Transfer lane](../lab/work/transfer/README.md) |
| Color–digit detection | [Minimum](../lab/work/vision/min_seed41_digit0_color1.pt), [Violations](../lab/work/vision/violations_seed41_digit0_color1.pt), [Probability product](../lab/work/vision/product_seed41_digit0_color1.pt), [ReLU spline](../lab/work/vision/spline_seed41_digit0_color1.pt) | TorchScript. Batch × 192 flattened channel-last RGB values in [0, 1] → one centered score per image. A score ≥ 0 identifies color-1 zero. [Detector protocol](../lab/work/vision/README.md) |
| Digit–style image generation | [20 TorchScript exports](../lab/work/generation/confirmed/weights) | Batch × 10 Gaussian latents → batch × 8 × 8 × 3 RGB. Each file fixes one omitted digit–style pair. [Sample sheet](../lab/work/generation/confirmed/heldout_samples.png) · [Generation CLI](../lab/work/generation/generate.py) |
| Glyph motion | [Six TorchScript exports](../lab/work/video/results/weights) | Batch × 14 float32 latents → batch × 48 × 64 × 64 × 3 RGB in [0, 1]. First 10 latents determine appearance; the remaining four determine initial position and velocity. The [sampling CLI](../lab/work/video/video.py) writes uint8 clips. [Motion report](../lab/work/video/README.md) |
| Character language model | [Initial head exports](../lab/work/language/results) and [fresh hybrid exports](../lab/work/language/fresh) | Next-character distributions from a text suffix. Initial arrays bundle neural weights, and fresh hybrids also bundle adapted 5-gram counts. Austen, Carroll, and Shelley have separate exports. [Initial and hybrid inference](../lab/work/language/REPORT.md) |

The affine-residual follow-up provides [solver code and results](../lab/work/residual/README.md). The original 01–07 archive provides experiment source, software checks and numerical outputs. Recreate the old trained models with the commands in the respective reports. The [Function Lab](../experiments/08_function_lab/README.md) generates its scalar test networks and compiled forms from source.

## Few-shot donor and control models

The transfer package contains two separate generation paths. The digit membership path folds a task-independent source and a supplied group of known digit identities into a binary classifier. Its frozen [prime classifier](../transfer/proof/primes/model.npz) and [custom group classifier](../transfer/proof/zero/model.npz) consume grayscale digit rows and output binary decisions and signed margins. The few-shot path emits a TorchScript graph containing a supervised or reconstruction donor and a freshly fit head. The [supervised](../transfer/proof/few/model.pt) and [reconstruction](../transfer/proof/reconstruction/model.pt) demos cover digits 5, 7 and 9 with three labeled support examples per class. [Input contracts and model commands](../transfer/README.md) · [Frozen replays](../transfer/proof/README.md) · [Transfer artifact checksums](../transfer/SHA256SUMS.txt)

The reuse study publishes the trained Opus donor, its router variants, scratch baselines, learned/random/fixed patch models, and follow-up exports. Arrays load with `np.load(path, allow_pickle=False)`. Use `opus_router.predict` with `router_donor.npz` or `reuse_engine.predict` with `fourier_patch_rbf.npz`. Both accept 64 raw pixels per row in 0–16. Five output columns represent digits 5–9. For `opus_source_donor.npz` the columns represent 0–4. The report provides executable examples and states which support draws the files use. [Export directory](../generator/reuse_results) · [Reuse guide](../generator/REUSE.md#reproduce-and-load)

The model packages use a mix of dense ReLU networks, structured NumPy solvers, and kernel or patch-feature controls. The frozen TorchScript [export manifest](../lab/EXPORTS.json) records hashes of measured and packaged files. Their optional debug records were stripped, and the packaged versions reproduced the matching original CPU outputs on sample inputs.
