# Experiments

Numbered studies are retained as self-contained research records. Read each report for its actual protocol, baselines, results and limitations. Run commands from the relevant experiment directory; use fresh output paths for reruns.

| ID | Study | Status |
| --- | --- | --- |
| 01 | [GPU regression, diffusion, zoo scaling and Vision-mini](01_gpu_weight_generation/REPORT.md) | Measured |
| 02 | [CPU flat/graph flow and dictionary ablation](02_cpu_graph_flow/RESEARCH_REPORT.md) | Measured; partial sensitivity run |
| 03 | [Composition of scalar networks](03_composer/README.md) | Measured |
| 04 | [Vision specialists](04_vision/README.md) | Measured |
| 05 | [Expert-routed weight generation](05_moe/README.md) | Measured |
| 06 | [Analytical and learned stitching adapters](06_stitch/README.md) | Measured |
| 07 | [Deep cross-architecture stitching](07_deep_stitch/README.md) | Measured |
| 08 | [Function algebra, attribution and probing](08_function_lab/README.md) | Measured |
| 09 | [Automatic donor compiler](09_donor_compiler/README.md) | Measured; standalone exports |
| 10 | [Nonlinear head / saturation follow-up](10_donor_saturation/PROTOCOL.md) | Protocol only; no results in this snapshot |

For the later task-specific studies, see [lab](../lab/README.md), [generator](../generator/README.md) and [transfer](../transfer/README.md). [Research journey](../docs/JOURNEY.md) · [Reproduction](../docs/REPRODUCE.md) · [Evidence record](../docs/PROGRESS.md).

Local copies of small dependency manifests and inputs are intentional where experiments are designed to run independently. Published weights, raw metrics and checksums are retained for verification. Do not replace historical evidence with a new run.
