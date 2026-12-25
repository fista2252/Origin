# ORIGIN progress and evidence

Update this dated record as experiments are run. Preserve the exact artifact or full commit ID used for each claim. Use [V1 readiness checklist](V1_CHECKLIST.md) for the acceptance criteria and [handoff](HANDOFF.md) to resume.

| Date | Milestone | Evidence and decision |
| --- | --- | --- |
| 2026-12-10–11 | Original checkpoint generation, nearest and blend controls, vision miniature experiments, and stitching | Nearest checkpoint and strong simple controls constrained the original broad hypothesis. Early synthetic-probe stitching showed useful behavioral alignment. [Archive provenance](../PROVENANCE.json) · [Initial review](RESEARCH_REVIEW.md) |
| 2026-12-12 | Function Lab | Demonstrated exact bounded scalar addition and nesting and measured the size penalty for flattening a deep hierarchy. [Protocol, tests, and results](../experiments/08_function_lab/README.md) |
| 2026-12-13–15 | Structured compilers, visual tasks, motion, and character modeling | Preserved numerical results, standalone exports, and limits. Strong controls often matched or exceeded the learned components. [Lab results](../lab/ORIGIN_results.md) · [Lab export digests](../lab/EXPORTS.json) |
| 2026-12-15 | Portable CSV generator, numeric benchmarks, and learned-weight reuse controls | Digits and Airfoil paired comparisons establish deployment tradeoffs. Learned digit reuse did not beat the strongest controls. [Real results](../generator/REAL_RESULTS.md) · [Reuse](../generator/REUSE.md) |
| 2026-12-15 | Digit remapping and few-shot classifiers | Prime remapping used zero membership examples and scored 446/450 on the original holdout. The supervised few-shot donor lost to matched random features at every tested shot count. The reconstruction follow-up used the original query IDs after results were known. [Transfer experiments and model files](../transfer/README.md) · [Saved scoring runs](../transfer/proof/README.md) |
| 2026-12-15 | V1 criteria and handoff | Acceptance locked for effective size, family breadth, per-family quality, matched lifecycle cost, automatic assembly, donor-value controls, and reload. Current decision is to hold scale. [V1 readiness checklist](V1_CHECKLIST.md) |
| 2026-12-15 | First ORIGIN test of sparse assembly with independently trained 103k-parameter donors | 96/96 pair and triple trials below 0.05 NMSE, versus 0/96 for matched random and unrelated banks. Saturating links passed 5/32. All six releases independently replayed. The protocol was locally frozen before scoring and published afterward. Keep scale on hold. [Protocol](../experiments/09_donor_compiler/PROTOCOL.md) · [Results and replay](../experiments/09_donor_compiler/README.md) |
| 2026-12-20–22 | Donor scaling, ceiling/diversity, and library vs one foundation model (Kaggle 2× T4) | Exps 56–57: a CIFAR-10 CNN library saturates at ~32 donors with 32 labels but keeps helping with more labels; off-domain donors do not beat same-domain ones. Exp 58: top-3 routing over 24 public pretrained models beat the best single model and fine-tuned DINOv2 on 5/6 datasets (pre-registered gate ≥4/6); stacking all 24 failed. [Exp 58](../experiments/58_library_vs_foundation/README.md) · [Registry](EXPERIMENT_REGISTRY.md) |
| 2026-12-22–25 | Equal-inference-cost test, SFS atoms closed, project paused | Exp 59: fine-tuning the library's own 3 picks and averaging them beats the frozen library on 5/6 datasets (.840 vs .804), so exp 58's win over fine-tuning does not hold. Exps 60–61: no shared atoms or neuron codebook in networks trained from scratch. [Exp 59](../experiments/59_equal_compute/README.md) · [Status of every wing](EXPERIMENT_REGISTRY.md) |

## Evidence index

| Claim or asset | Where to verify |
| --- | --- |
| Original release inputs and excluded items | [Provenance](../PROVENANCE.json) and [historical validation](../VALIDATION.md) |
| Historical claims and negative results | [Journey](JOURNEY.md) and source-linked experiment reports |
| Lab export contracts, artifact checksums | [Models](MODELS.md) and [export manifest](../lab/EXPORTS.json) |
| Conventional baseline data and splits | [Public benchmark data](../generator/benchmarks/README.md) and [paired split manifest](../generator/benchmarks/splits.json) |
| Zero-example remapping and all-subset evaluation | [Frozen results](../transfer/zero/evaluation.json) and [zero-example report](../transfer/zero/README.md) |
| Few-shot sample-level predictions and controls | [Original metrics](../transfer/fewshot/metrics.json), [follow-up metrics](../transfer/fewshot/followup_metrics.json), and [few-shot report](../transfer/fewshot/README.md) |
| Released transfer file digests | [SHA-256 manifest](../transfer/SHA256SUMS.txt) |
| 103k-donor experiment, rows, and release weights | [Frozen protocol](../experiments/09_donor_compiler/PROTOCOL.md), [per-method rows](../experiments/09_donor_compiler/results.csv), [summary](../experiments/09_donor_compiler/summary.json), and [measured and release SHA-256 digests](../experiments/09_donor_compiler/export_manifest.json) |

Each new entry should record date, protocol version, exact commit or artifact digests, commands, environment, split/seed IDs, primary metric and uncertainty, lifecycle costs, export verification, and the resulting decision.
