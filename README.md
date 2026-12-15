# ORIGIN

**Research on constructing neural models from existing computation.**

[Website](https://fista2252.github.io/Origin/) · [Research](docs/JOURNEY.md) · [Models](docs/MODELS.md) · [Contribute](CONTRIBUTING.md)

[![CPU checks](https://github.com/fista2252/Origin/actions/workflows/ci.yml/badge.svg)](https://github.com/fista2252/Origin/actions/workflows/ci.yml)
[![MIT code license](https://img.shields.io/badge/code%20license-MIT-blue.svg)](LICENSE)

Can previously learned computation be reused to build useful neural networks for new tasks, at a lower total cost than repeated full training? ORIGIN investigates weight generation, model composition, analytical solvers, and adaptation. It is an experimental research project, not a general-purpose weight generator or a production foundation model.

## Try ORIGIN

Replay a published standalone regression model. Python and NumPy are sufficient; no GPU or training is required.

```sh
git clone https://github.com/fista2252/Origin.git
cd Origin
python -m pip install numpy
python -B lab/demo.py
```

The command verifies 1,024 saved predictions and recomputes the recorded NMSE of 0.002335473895. This is a selected passing example, not an estimate of general performance.

To construct a new model from a labeled numeric CSV:

```sh
cd generator
python -m pip install -r requirements.txt
python origin.py train --data examples/resistor_train.csv --target voltage_v --task regression --out runs/resistor
python runs/resistor/model.py --data examples/resistor_input.csv --out resistor_predictions.csv
```

Expected predictions: approximately 3, 9 and 15 volts. The exported model runs independently. Windows users can also open [Start_ORIGIN.cmd](generator/Start_ORIGIN.cmd). See the [generator guide](generator/README.md) for supported inputs and the [reproduction guide](docs/REPRODUCE.md) for more examples.

## Selected results

| Study | Result | Limitation |
| --- | --- | --- |
| [Donor compiler](experiments/09_donor_compiler/README.md) | 96/96 pair and triple trials below 0.05 NMSE; 0/96 for matched random and unrelated banks | One synthetic regression domain; 32 or 64 target labels. Only 5/32 saturating-link trials passed. |
| [Original weight generators](docs/RESEARCH_REVIEW.md) | Nearest checkpoint 0.055 NMSE vs best main-pilot diffusion 0.070 | Small synthetic model populations; near-copying and negative transfer. |
| [Function algebra](experiments/08_function_lab/README.md) | Exact scalar ReLU addition and nesting to numerical precision | Explicit representations may grow exponentially with depth. |
| [CSV generator](generator/REAL_RESULTS.md) | Median 97.74% digit accuracy and 0.801 airfoil R² | Strong controls reached 98.87% and 0.878 R². |
| [Digit transfer](transfer/README.md) | Prime-membership remapping scored 446/450 with zero target membership examples | Source learned all ten digits. Few-shot transfer lost to matched random CNNs. |

Evidence snapshot: 15 December 2026. Results are benchmark-specific and cannot be pooled. The donor compiler emits independently reloadable models with 206,086–309,131 effective parameters. Cross-family transfer, matched lifecycle savings, and integrated V1 readiness remain open. See the [V1 criteria](docs/V1_CHECKLIST.md) and [full evidence record](docs/PROGRESS.md).

## Repository guide

| Path | Purpose |
| --- | --- |
| [experiments/](experiments/README.md) | Numbered studies: protocols, source code, tests and measured results |
| [generator/](generator/README.md) | Portable CSV-to-model generator, CLI and desktop app |
| [lab/](lab/README.md) | Continued scalar, vision, motion and language experiments |
| [transfer/](transfer/README.md) | Zero-example remapping, few-shot controls and standalone exports |
| [docs/](docs/README.md) | Research history, model catalog, reproduction, current milestones and website |

Start with the [research journey](docs/JOURNEY.md) for the scientific argument, or the [model catalog](docs/MODELS.md) for runnable artifacts.

## Contributing

Independent replication, stronger baselines, better portability and new controlled experiments are welcome. Browse the [good first issues](https://github.com/fista2252/Origin/labels/good%20first%20issue) or [open research tasks](https://github.com/fista2252/Origin/issues). Read [CONTRIBUTING.md](CONTRIBUTING.md) before starting a new experiment.

To run the historical software tests from the repository root:

```sh
python -m pip install -r requirements.txt
python run_tests.py
```

Automated checks verify software and released artifacts; they do not establish scientific generalization.

## Citation and license

Use [CITATION.cff](CITATION.cff) and identify the exact commit and experiment. Original software and associated documentation are [MIT licensed](LICENSE) to the extent the copyright holders can license them. Datasets, model weights and third-party material have separate terms; see [licensing scope](LICENSING.md).

[Original archive provenance](PROVENANCE.json) · [Historical validation](VALIDATION.md) · [Export hashes](lab/EXPORTS.json)
