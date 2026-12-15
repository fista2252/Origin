# ORIGIN V1 readiness checklist

**Status on 15 December 2026:** Research prototype. Standalone execution is demonstrated on historical exports. Integrated V1 readiness and the case for scaling remain open.

V1 requires all rows below to pass on one frozen evaluation. Report per-family results and paired uncertainty, and keep failed trials in the evidence record.

| Gate | Pass condition | Status on 15 December 2026 |
| --- | --- | --- |
| Model scale | Build independently reloadable target models in the 100,000–1,000,000 effective-parameter band. Report learned, generated, fixed, shared, and serialized counts. Count each distinct parameter affecting inference once. Padding, dead branches, and duplicated or tied values used to inflate the count are excluded. | Open. Prior experiments include a 105,255-parameter character model, but its generated head gave little improvement and does not satisfy the joint V1 gates. |
| Breadth | Pass on three genuinely different task families with distinct targets, data-generating processes, and appropriate controls. Use new held-out target tasks and independent donor populations or lineages. Different configurations or output names on the same dataset count as one family. | Open. There are multiple historical lanes and no single shared V1 evaluation. |
| Matched quality | Achieve ≥95% of conventional quality in each family relative to a strong tuned, preregistered conventional reference. Freeze the metric and normalization per family. For accuracy or AP, compare the retained performance above chance or an agreed null. For lower-is-better errors or loss, use a fixed positive metric and require baseline error divided by ORIGIN error ≥0.95. Where a ratio is ill-defined, lock an absolute noninferiority margin before evaluation. | Open. Digits has close portable scores on three splits. Airfoil and character modeling expose quality gaps, and a few-shot trained donor lost to matched controls. |
| Lifecycle cost | Demonstrate ≥10× savings over the matched baseline on the preregistered lifecycle cost at the specified deployment workload, after the quality gate passes. Count source preparation or training, selection and tuning, construction, export, validation, load, and inference. Report hardware, wall time, peak memory, artifact size, target count, query volume, and cold-start and amortized numbers. Compare equal support and inference workloads. | Open. Component-only timing advantages exist. Matched end-to-end savings have yet to be established. |
| Automatic construction | Given a task specification, eligible sources and any budgeted support rows, automatically select and translate source components and assemble the generated weights. Export a runnable graph. Preserve selection decisions, source IDs, code and weights in a manifest. | Partial. The CSV tool auto-selects features and emits weights. Structured studies rely on supplied operators or interfaces. A cross-family automatic source-to-export pipeline remains open. |
| Value of learned sources | Trained donors beat matched random donors on the frozen primary metric across independent target episodes, with a paired interval excluding zero. Include no-donor, fixed or random features, scratch and appropriate shuffled or wrong-donor controls. Match architecture, capacity, source eligibility, target data, and search budget. | Open. Controlled digit studies found negative transfer or a gain attributable to fixed features. |
| Standalone reload | Launch a fresh process with only the export, declared inference runtime, and evaluation inputs. Check shape, dtype, predictions, tolerance, and artifact hashes against the generating run. | Demonstrated for historical exports. Required again for every qualifying V1 model. |
| Scaling | Review every gate before expanding model size or compute. Scale only when the evidence supports all gates. A failed or inconclusive gate yields a smaller hypothesis-driven test with a defined stop rule. | Hold scale. The historical record supports targeted follow-up and the existing tools. |

## Evaluation protocol

1. Freeze the task and donor pools, public data versions and licenses, source exposure rules, development and query splits, conventional baselines, repeats, seeds, metrics, artifact tolerance, quality margins, and cost workload. Put the lock in Git before scoring.
2. Compare paired methods on identical target tasks and support. Distinguish **zero-example remapping** of source-known factors, **zero-example transfer to an unseen concept** excluded from all source data and supervision, and **few-shot adaptation** with exact target label counts. Treat fresh remapping combinations as evidence for composition only. Record all target labels, prompts, metadata, examples, and probe queries available during construction.
3. Preserve per-task scores, donor-ablation effects, failures, evidence of source overlap exclusion, peak memory, build and reload costs, and raw predictions. Resample at the level of independently drawn tasks or source populations. A fixed query split across repeated support draws only supports uncertainty conditional on those queries.
4. Archive the executable model, inference command, environment, protocol ID, seeds, data and code references, SHA-256 hashes, score table, and explicit gate decision. Add a dated entry to the progress record.

## Existing evidence

- [Research journey](JOURNEY.md) traces the weight-only, stitching, composition, structured solver, generation, and transfer studies.
- [Model catalog](MODELS.md) and [reproduction guide](REPRODUCE.md) identify downloadable artifacts and verification commands.
- [Digits membership and few-shot transfer](../transfer/README.md) records the positive zero-example remapping result and the independent learned versus random few-shot comparison.
- [V1 progress and evidence](PROGRESS.md) records dated checks, artifact hashes, and pending work.
- [Handoff](HANDOFF.md) explains where to resume.
