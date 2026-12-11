# ORIGIN — Weight-space learning and neural model composition

**Research archive · 11 December 2026 · Status: shelved / exploratory**

ORIGIN investigates whether a system can learn from populations of trained neural-network weights and synthesize useful parameters for new tasks without optimizing a target model on its original training examples. This repository documents negative results and limited positive findings. It is not a pretrained foundation model or a claim of a novel state-of-the-art method.

## Findings

| Study | Reported result | Interpretation |
|---|---|---|
| Synthetic regression and diffusion | Nearest checkpoint 0.055 NMSE; best diffusion 0.070 | Retrieval wins; diffusion frequently copies checkpoints. |
| Zoo scaling, 48–768 target networks | Regression 0.131 → 0.104 NMSE | Retrieval remains better; fixed training-step budget confounds scaling. |
| Vision attribute composition | Auxiliary weights improve generator error by 25–31% across 10 zoos | Ridge regression wins; held-out combinations occurred in training images without combination labels. |
| Graph flow and dictionaries | Diverse 1.292 NMSE vs target-only 1.104 | No positive transfer. |
| Function composition | Learned 0.001070 NMSE; larger linear combination 0.000472 | Known functions compose; simple baseline wins. |
| Specialist vision composition | Classification + localization 64.10% detection@50 | Manual composition works; weight averaging fails. |
| MoE | Semantic sparse MoE BCE 0.3065 → 0.3267 with auxiliary weights | Reduced interference, not positive transfer. |
| Synthetic-probe stitching | Early 92.58%; deep spatial 86.91% accuracy | Small-CNN calibration works; fitted random-source control missing. |

Metrics are benchmark-specific and cannot be pooled. The proposed leakage-free compositional confirmation was not run. The experiments do not establish universal cross-modal weight generation.

## Documentation

- [Consolidated research review](docs/RESEARCH_REVIEW.md)
- [Original scientific hypotheses](docs/ORIGINAL_HYPOTHESES.md)
- [Archive provenance](PROVENANCE.json)

## Experiments

| Directory | Contents |
|---|---|
| [01_gpu_weight_generation](experiments/01_gpu_weight_generation/REPORT.md) | Main GPU study, scaling sweep, frozen vision protocol, replication, ridge baselines |
| [02_cpu_graph_flow](experiments/02_cpu_graph_flow/RESEARCH_REPORT.md) | Flat and graph flow, dictionary ablation, partial sensitivity run |
| [03_composer](experiments/03_composer/README.md) | Mathematical function composition |
| [04_vision](experiments/04_vision/README.md) | Specialist CNN composition |
| [05_moe](experiments/05_moe/README.md) | Dense and expert-routed weight generation |
| [06_stitch](experiments/06_stitch/README.md) | Learned and analytical adapters |
| [07_deep_stitch](experiments/07_deep_stitch/README.md) | Cross-architecture stitching and spatial adapters |

Each folder retains original experiment code, tests and numerical results. Run commands from the relevant experiment directory. Generated checkpoints and runtime logs are excluded; regenerate checkpoints using the source training scripts. Use fresh working copies or output directories to avoid overwriting the archived measurements.

## Reproduction

Use Python 3.11–3.13 with compatible versions of PyTorch, NumPy, SciPy and scikit-learn. A virtual environment is recommended. Install a compatible CUDA PyTorch wheel separately if needed. CPU is adequate for the small pilots and test suites.

```sh
python -m pip install -r requirements.txt
python run_tests.py
```

To reanalyze existing replication measurements without training:

```sh
cd experiments/01_gpu_weight_generation
python analyze_rep.py
```

See the experiment reports for historical training commands. The original `replicate.sh` references a Windows virtual environment; adapt its interpreter path to your environment. Software and hardware differences can change numerical results. Tests check implementation behavior, not scientific validity.

## Publication and limitations

This is a curated exploratory research archive, not a peer-reviewed paper. No large pretrained language, image or audio models were used. Several experiments share source models or data splits. The vision composition result has a known instance-exposure confound, and the spatial stitching extension is exploratory. Strong simple baselines frequently outperform the learned generators.

Internal agent prompts, speculative designs, redundant copies, execution logs, tracebacks and regenerable binaries were excluded. Original scientific code and numerical CSV/JSON are retained; reports were edited for public presentation. No license has been selected, and no reuse permission is implied by publication. The bibliography is historical and has not been independently reverified in this packaging pass.
