<p align="center">
  <img src="docs/assets/origin-masthead.svg" alt="ORIGIN — neural model construction through computational reuse" width="100%">
</p>

<p align="center">
  <a href="https://fista2252.github.io/Origin/"><strong>Project website ↗</strong></a> &nbsp;·&nbsp;
  <a href="docs/JOURNEY.md">Research</a> &nbsp;·&nbsp;
  <a href="docs/MODELS.md">Models</a> &nbsp;·&nbsp;
  <a href="docs/REPRODUCE.md">Reproduce</a> &nbsp;·&nbsp;
  <a href="CONTRIBUTING.md">Contribute</a>
</p>

<p align="center">
  <a href="https://github.com/fista2252/Origin/actions/workflows/ci.yml"><img alt="CPU checks" src="https://github.com/fista2252/Origin/actions/workflows/ci.yml/badge.svg"></a>
  <a href="LICENSE"><img alt="MIT code license" src="https://img.shields.io/badge/code%20license-MIT-blue.svg"></a>
</p>

## Research question

Can previously learned computation be reused to build useful neural networks for new tasks, at a lower total cost than repeated full training? ORIGIN investigates weight generation, model composition, analytical solvers, and adaptation. It is an experimental research project, not a general-purpose weight generator or a production foundation model.

## Try ORIGIN

### 01 · Replay a published model

Replay a published standalone regression model. Python and NumPy are sufficient; no GPU or training is required.

```sh
git clone https://github.com/fista2252/Origin.git
cd Origin
python -m pip install numpy
python -B lab/demo.py
```

The command verifies 1,024 saved predictions and recomputes the recorded NMSE of 0.002335473895. This is a selected passing example, not an estimate of general performance.

### 02 · Construct a model from a CSV

From the cloned repository, construct a standalone model from labeled numeric examples:

```sh
cd generator
python -m pip install -r requirements.txt
python origin.py train --data examples/resistor_train.csv --target voltage_v --task regression --out runs/resistor
python runs/resistor/model.py --data examples/resistor_input.csv --out resistor_predictions.csv
```

Expected predictions: approximately 3, 9 and 15 volts. The exported model runs independently. Windows users can also open [Start_ORIGIN.cmd](generator/Start_ORIGIN.cmd). See the [CPU resistor walkthrough](generator/README.md#cpu-resistor-walkthrough), the [generator guide](generator/README.md) for supported inputs and the [reproduction guide](docs/REPRODUCE.md) for more examples.

## Research evidence

> **Status (25 Dec 2026): paused.** ORIGIN's main claim did not survive its strongest test. Routing each task to 3 of 24 frozen public models beat fine-tuned DINOv2 on 5 of 6 image datasets ([exp 58](experiments/58_library_vs_foundation/README.md)), but **fine-tuning those same 3 models and averaging them beats the frozen library on 5 of 6** (0.840 vs 0.804 mean balanced accuracy) at the same inference cost ([exp 59](experiments/59_equal_compute/README.md)). The frozen library remains much cheaper to train. [What is closed and what is parked](docs/EXPERIMENT_REGISTRY.md#project-status-paused-25-december-2026).
>
> Earlier results **confirm published findings**; they are not new discoveries.
> - A library of trained models, combined through its outputs, beats training from scratch with few labels, including on real CIFAR-10 CNNs and unseen classes. Prior work: [Luo et al., ICML 2023](https://arxiv.org/abs/2301.12246); [SUR, ECCV 2020](https://arxiv.org/abs/2003.09338).
> - Combining all models beats picking a few. Prior work: [Hub-Pathway](https://arxiv.org/abs/2206.03726); [ZooD](https://arxiv.org/abs/2210.09236).
> - Zero-shot weight generation only interpolates. Prior work: [Zeng et al., CVPR 2026](https://arxiv.org/abs/2506.07998).
>
> One question is worth testing first if work resumes: does the library's **choice of models** help fine-tuning, or would any 3 good models do as well? A **mixed-modality** library is also untested; our literature review found no prior work on it ([`docs/NOVELTY_REVIEW_2026-12-19.md`](docs/NOVELTY_REVIEW_2026-12-19.md)), but that does not prove it is open.


| Study | Result | Limitation |
| --- | --- | --- |
| [Library vs fine-tuning the same models](experiments/59_equal_compute/README.md) | **Negative.** Fine-tuned top-3 ensemble 0.840, frozen library 0.804, fine-tuned single pick 0.804. The library wins 1/6 datasets against the ensemble and 5/6 against the single pick. | Image only; 3 draws; one untuned fine-tuning recipe; no control for which 3 models are chosen. |
| [Library vs one foundation model](experiments/58_library_vs_foundation/README.md) | Top-3 routing over 24 public models beats best single model, DINOv2 linear and fine-tuned DINOv2 on 5/6 datasets (mean balanced accuracy 0.804 vs 0.780 / 0.699 / 0.778). Stacking all 24: 3/6. | Image only; 3 draws; ~3× inference parameters; the fine-tuned baseline was too weak (see exp 59). |
| [SFS atoms: toy and real-network tests](experiments/61_neuron_codebook/README.md) | **Closed (negative).** 1-D atom libraries fail every gate ([exp 60](experiments/60_sfs_atoms/README.md)); 50 independently trained MLPs share no neuron vocabulary and no low-rank subspace in deep layers (exp 61). Shared structure comes from shared pretraining, not from training itself. | Small MLPs on small image datasets; not tested on pretrained models. |
| [Donor scaling, ceiling and diversity](experiments/57_ceiling_diversity/README.md) | 64 vs 16 CIFAR-10 donors cuts unseen-class error 28% at 2,048 labels; with 32 labels the library saturates at ~32 donors ([56](experiments/56_donor_scaling/README.md)). Donors from CIFAR-100/SVHN never beat same-domain donors at equal count. | One small CNN architecture. |
| [Real CIFAR-10 model zoo](experiments/55_cifar_model_zoo/README.md) | 16 frozen CNNs beat a scratch CNN at 32 and 128 labels: 6/6 known-class and 6/6 unseen-class cells. +0.06 to +0.10 AUC at 32 labels. | Small CNNs, one dataset, 3 seeds; untuned scratch and fine-tuning baselines. |
| [Five-bank replication](experiments/47_five_bank_replication/README.md) | The donor compiler beats random and unrelated donors and every baseline in 5/5 independent banks | Synthetic; near-perfect donors. Robust to 36 distractors ([50](experiments/50_distractor_scaling/README.md)) and to donors about 95% accurate ([51](experiments/51_donor_quality_curve/README.md)). |
| [How to combine donors](experiments/54_real_digits_frozen/README.md) | On real data, one regularised model over all donor outputs ties or beats sparse donor selection (exps 54, 55). Sparse selection wins 11–20× in-grammar on synthetic data ([53](experiments/53_all_donor_baseline/README.md)). | The sparse win is partly built into the synthetic grammar. |
| [Zero-shot zoo synthesis](experiments/48_strict_h1_digits_zoo/README.md) | Generated networks reach AUC 0.974 with zero target training, vs 0.896 retrieval and 0.963 interpolation (5/5 seeds) | Only new mixes of known concepts; the edge over interpolation is small. |
| [Weight-space merging](experiments/52_weight_space_merging/README.md) | Task-arithmetic merging is 176–275× worse than combining outputs | Small MLPs from a shared base. |
| [Donor compiler](experiments/09_donor_compiler/README.md) | 96/96 pair and triple trials below 0.05 NMSE; 0/96 for matched random and unrelated banks | One synthetic regression domain; 32 or 64 target labels. Only 5/32 saturating-link trials passed. |
| [Original weight generators](docs/RESEARCH_REVIEW.md) | Nearest checkpoint 0.055 NMSE vs best main-pilot diffusion 0.070 | Small synthetic model populations; near-copying and negative transfer. |
| [Function algebra](experiments/08_function_lab/README.md) | Exact scalar ReLU addition and nesting to numerical precision | Explicit representations may grow exponentially with depth. |
| [CSV generator](generator/REAL_RESULTS.md) | Median 97.74% digit accuracy and 0.801 airfoil R² | Strong controls reached 98.87% and 0.878 R². |
| [Digit transfer](transfer/README.md) | Prime-membership remapping scored 446/450 with zero target membership examples | Source learned all ten digits. Few-shot transfer lost to matched random CNNs. |

Evidence snapshot: 25 December 2026 (full record in the [experiment registry](docs/EXPERIMENT_REGISTRY.md)). Older rows date from 15 December 2026. Results are benchmark-specific and cannot be pooled. The donor compiler emits independently reloadable models with 206,086–309,131 effective parameters. Cross-family transfer, matched lifecycle savings, and integrated V1 readiness remain open. See the [V1 criteria](docs/V1_CHECKLIST.md) and [full evidence record](docs/PROGRESS.md).

## Explore the repository

| Path | Purpose |
| --- | --- |
| [experiments/](experiments/README.md) | Numbered studies: protocols, source code, tests and measured results |
| [generator/](generator/README.md) | Portable CSV-to-model generator, CLI and desktop app |
| [lab/](lab/README.md) | Continued scalar, vision, motion and language experiments |
| [transfer/](transfer/README.md) | Zero-example remapping, few-shot controls and standalone exports |
| [docs/](docs/README.md) | Research history, model catalog, reproduction, current milestones and website |

Read the [project vision](docs/VISION.md) for the long-term goal. Start with the [research journey](docs/JOURNEY.md) for the scientific argument, or the [model catalog](docs/MODELS.md) for runnable artifacts.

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
