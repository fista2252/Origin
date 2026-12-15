# ORIGIN — Neural model generation and computational reuse

[![License: MIT (original code)](https://img.shields.io/badge/code%20license-MIT-blue.svg)](LICENSE)
[![CPU checks](https://github.com/fista2252/Origin/actions/workflows/ci.yml/badge.svg)](https://github.com/fista2252/Origin/actions/workflows/ci.yml)
[![Contributions welcome](https://img.shields.io/badge/contributions-welcome-brightgreen.svg)](CONTRIBUTING.md)
[![Good first issues](https://img.shields.io/github/issues/fista2252/Origin/good%20first%20issue)](https://github.com/fista2252/Origin/labels/good%20first%20issue)

**Research goal:** reduce the cost of building new neural networks by reusing learned computations, generating weights, and solving for task-specific parameters instead of repeating full training.

ORIGIN is a Python/PyTorch/NumPy research prototype for weight-space learning, model composition, meta-learning, model stitching, few-shot adaptation, and standalone model construction. It publishes negative results and strong simple baselines alongside positive findings; it is not a general-purpose pretrained weight generator.

**Join the research:** [Contributing guide](CONTRIBUTING.md) · [Good first issues](https://github.com/fista2252/Origin/labels/good%20first%20issue) · [Open research tasks](https://github.com/fista2252/Origin/issues) · [How to cite](CITATION.cff)

ORIGIN investigates how to build a runnable model for a new task by reusing computation or solving for new weights. It began with a weight-only hypothesis: could a generator trained on a population of checkpoints synthesize better target networks? Retrieval and simple fitted baselines repeatedly won. The later work moved to narrower questions about which parts of a model could be compiled, reused, or fitted cheaply. This repository contains the successful models, the controls they lost to, and the software and measurements behind both.

[Research journey](docs/JOURNEY.md) · [Model catalog](docs/MODELS.md) · [Reproduction guide](docs/REPRODUCE.md) · [V1 checklist](docs/V1_CHECKLIST.md) · [Dated progress](docs/PROGRESS.md) · [Research handoff](docs/HANDOFF.md)

**Latest experiment, 15 December 2026.** ORIGIN automatically assembled 206,086–309,131-parameter models from independently trained donors. With 32 or 64 support labels, all 96 pair and triple trials scored below 0.05 NMSE, while none of the matched random or unrelated-donor trials did. On a saturating-link stress test, only 5 of 32 trials passed the same threshold. Six standalone models and their probe data are available to replay. The result establishes useful donor reuse within one controlled regression domain. V1 remains open on breadth and lifecycle cost. [Stand-alone experiment](experiments/09_donor_compiler/README.md) · [Prior work](docs/PRIOR_ART.md)

## Try it

### Generate a model from a CSV

On Windows, open [Start_ORIGIN.cmd](generator/Start_ORIGIN.cmd). The desktop app offers the digits, airfoil, and resistor examples and accepts a labeled numeric CSV for classification or regression. Each run exports a self-contained NumPy predictor, a JSON description, and a weight archive. The [desktop guide](generator/DESKTOP.md) covers Python and Tk setup.

From the repository root, this CPU-only example builds a regression model and runs the exported predictor. Expected predictions are approximately **3, 9, and 15 volts**. Choose a fresh output directory for another training run.

```sh
cd generator
python -m pip install -r requirements.txt
python origin.py train --data examples/resistor_train.csv --target voltage_v --task regression --out runs/resistor
python runs/resistor/model.py --data examples/resistor_input.csv --out resistor_predictions.csv
```

[Generator CLI and CSV format](generator/README.md) · [Measured real-data benchmark](generator/REAL_RESULTS.md) · [Learned-weight reuse study](generator/REUSE.md)

### Replay a held-out model

From the repository root with NumPy installed, run `python -B lab/demo.py`. It reloads a 4,170-byte mixed-wave model, checks 1,024 saved predictions, and recomputes **0.002335473895 NMSE** against the **0.01** pass threshold. The demo uses a passing episode selected after scoring. [Full lab results and bundle map](lab/ORIGIN_results.md)

### Generate a digit classifier from a frozen donor

From `transfer/`, with NumPy installed, run `python transfer.py zero --positive 2,3,5,7`. The prime classifier used zero target membership labels and scored **446/450** on the recorded holdout. The source learned a representation of all ten digits. The separate few-shot experiment adapted from digits 0–4 to digits 5–9. At five examples per class, the trained CNN with a ridge head reached **79.48%**, versus **89.24%** for the matched random CNN and **91.47%** for augmented pixel RBF across 13 fixed support draws. [Transfer guide](transfer/README.md) · [Standalone scoring examples](transfer/proof/README.md)

### See the motion comparison

[![Animated motion study across six held-out appearance and motion combinations](lab/work/video/results/motion_study.gif)](lab/work/video/README.md)

The motion study measures how well pretrained glyph decoders combine with separately fitted trajectory rules. Across 144 clips, the family-specific model reached **0.291 px** center RMSE, versus **5.049 px** for pooled dynamics and **31.332 px** for constant velocity. All three start from the same initial positions and velocities. The clips use a fixed low-resolution renderer and synthetic motion rules. [Motion protocol and raw results](lab/work/video/README.md)

## Results at a glance

| Study | Result | Scope of the measurement |
| --- | --- | --- |
| Original weight generators | Best mixture diffusion **0.070 NMSE** vs nearest checkpoint **0.055**. More diverse auxiliary weights hurt, and near-copying explained the strongest diffusion results. | Small aligned MLP populations and interpolated synthetic tasks. [Original review](docs/RESEARCH_REVIEW.md) |
| Function Lab | Compiled addition and nesting of scalar ReLU models matched source behavior to about **10⁻¹⁵**. At depth 14, one exact flat representation grew from **85** to **49,153 parameters**. | Bounded 1D functions with supplied operations. [Function Lab](experiments/08_function_lab/README.md) |
| Adaptive scalar compiler | **72/72** noisy-support and **48/48** periodic tasks passed. Original compiler **50/72** and **2/48**. | Fresh coefficients and seeds within known donor and link families. [Adaptive confirmation](lab/work/adaptive/README.md) |
| New scalar donors | Sparse-index solver **168/168**, frozen adaptive solver **54/168**, and raw-input RBF **4/168**. A separate residual follow-up corrected asymmetric-link failures. | Synthetic donor functions, target support labels, and sparse projections. [Transfer](lab/work/transfer/README.md) · [Residual follow-up](lab/work/residual/README.md) |
| Digits, detection and generation | ReLU detection spline matched the exact probability product at **3.01%** standard and **10.18%** shifted balanced error. The generated images reproduced a procedural style effect, while simpler controls scored higher on recognition. | Real 8×8 glyphs with synthetic colors and styles. [Detection](lab/work/vision/README.md) · [Generation](lab/work/generation/REPORT.md) |
| Character language modeling | The fresh hybrid gained **0.025–0.055 bits per character** over an adapted 5-gram. Generating its neural head accounted for **0.0004–0.0015** against the matched untouched-head hybrid. | Three fresh novels, shared source checkpoint, and the same author support passages. [Language](lab/work/language/REPORT.md) |
| Portable CSV generator | Default ORIGIN reached median **97.74%** digit accuracy and **0.801 R²** on airfoil. Best tested controls reached **98.87%** and **0.878 R²**. | Three frozen splits on each dataset. [Paired benchmark](generator/REAL_RESULTS.md) |
| Learning from reusable weights | On 13 five-shot draws, trained-donor routing reached **89.93%**, scratch routing **90.12%**, and raw RBF **90.85%**. Fresh source-only selection assigned both donor channels zero weight. | Controlled digits 0–4 → 5–9 transfer. [Reuse and fresh-blind follow-up](generator/REUSE.md) |
| Digit membership and few-shot transfer | **98.89%** average balanced accuracy over 1,008 non-auxiliary digit subsets on one holdout. Supervised CNN transfer lost to matched random CNN features at all three support sizes. | Zero-example remapping of learned labels and a separate few-shot test of source-disjoint digit labels. [Subset sweep](transfer/zero/README.md) · [Few-shot controls](transfer/fewshot/README.md) |

The evidence supports standalone exports, closed-form construction on structured tasks, and specific deployment tradeoffs. General positive transfer from heterogeneous checkpoints and lifecycle savings at matched quality on larger models remain open. The dated V1 checklist records the acceptance criteria and scaling decision. [V1 checklist](docs/V1_CHECKLIST.md) · [Study limitations](docs/JOURNEY.md)

## Study index

| Original experiment | Code, protocol, and results |
| --- | --- |
| 01 · GPU regression, diffusion, scaling, and Vision-mini | [Report](experiments/01_gpu_weight_generation/REPORT.md) |
| 02 · CPU flat flow, graph flow, and dictionary ablation | [Report](experiments/02_cpu_graph_flow/RESEARCH_REPORT.md) |
| 03 · Composition of trained scalar functions | [Report](experiments/03_composer/README.md) |
| 04 · Classification, localization, and segmentation specialists | [Report](experiments/04_vision/README.md) |
| 05 · Dense and sparse expert-routed generation | [Report](experiments/05_moe/README.md) |
| 06 · Learned and analytic adapters | [Report](experiments/06_stitch/README.md) |
| 07 · Cross-architecture and spatial stitching | [Report](experiments/07_deep_stitch/README.md) |
| 08 · Exact function algebra, attribution, probing, and depth | [Report](experiments/08_function_lab/README.md) |
| 09 · Automatic pair and triple assembly with independently trained 103k-parameter donors | [Report, weights, and replay](experiments/09_donor_compiler/README.md) |

| Continued experiments | Code, protocol, and results |
| --- | --- |
| Scalar compilation and learned shrinkage | [Compiler](lab/work/compiler/REPORT.md) · [Learned shrinkage](lab/work/meta/README.md) · [Reserved-pair audit](lab/work/blind/README.md) · [Adaptive compiler](lab/work/adaptive/README.md) |
| New donor family and asymmetric links | [Sparse-index transfer](lab/work/transfer/README.md) · [Affine residual](lab/work/residual/README.md) |
| Vision, image synthesis, and motion | [Detection](lab/work/vision/README.md) · [Image generation](lab/work/generation/REPORT.md) · [Motion](lab/work/video/README.md) |
| Character modeling | [Language](lab/work/language/REPORT.md) |
| Numeric CSV generation and transfer | [Technical details and Claude Opus 5.5 attribution](generator/engine_notes.md) · [Real-data measurements](generator/REAL_RESULTS.md) · [Reuse controls](generator/REUSE.md) |

## Archive and licensing

This is exploratory research. Metrics are benchmark-specific. Some repetitions share underlying data, and software checks cover implementation behavior. [Historical validation](VALIDATION.md) · [Original archive provenance](PROVENANCE.json) · [Export checksums](lab/EXPORTS.json)

Original ORIGIN source code and associated documentation, to the extent the project copyright holders can license them, are available under the [MIT License](LICENSE). Model weights, datasets, third-party material, and other non-code research artifacts are not automatically covered. See [licensing scope](LICENSING.md), the [benchmark data index](generator/benchmarks/README.md), and applicable study reports for separate terms. Contributions are welcome; see [CONTRIBUTING.md](CONTRIBUTING.md).
