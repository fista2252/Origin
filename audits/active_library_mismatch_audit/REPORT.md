# Active task-specification: library-mismatch confidence audit

Date: 2026-12-17

## Scope and classification

This is a bounded independent audit of the already-published 96-trial CPU pilot in `experiments/active_task_specification`. It is **not** a new model-training experiment and is **not** evidence for strict H1 or H2. The pilot explicitly queries the target task and selects from a fixed library, so it is target-information-dependent active identification/adaptation.

The question audited here is narrower and not previously resolved by the reported headline: does posterior mass over the candidate library remain a reliable confidence signal when the true target is outside that library?

## Frozen audit procedure

Before interpreting outcomes, fix the scope to the committed `README.md`, `run.py`, and `summary.json` at branch `research/active-task-specification`.

- Use the existing 96 seeded trials, 8-bit Boolean input space, 112-member classifier library, 128 query-pool inputs and 128 held-out evaluation inputs.
- Do not change seeds, rerun policies, tune a rejection threshold, or inspect new target examples.
- Compare only the already-published 16-answer aggregates for in-library and out-of-library XOR targets, at 0% and 10% answer corruption.
- Compute the posterior-confidence minus held-out-accuracy gap from the reported aggregate means.
- Treat these aggregate gaps as descriptive diagnostics, not a calibration curve, confidence interval, or significance test.
- A usable reject gate would require per-trial predictions, posterior values, target membership labels, and a threshold frozen on a separate validation set. Those artifacts are not present in the inspected summary.

## Exact published measurements

From `summary.json` (all rows n=96):

| Target family | Noise | Policy | Answers | Held-out accuracy | Mean posterior |
|---|---:|---|---:|---:|---:|
| In-library | 0% | adaptive | 16 | 1.000000 | 1.000000 |
| In-library | 10% | adaptive | 16 | 0.982829 | 0.935124 |
| Out-of-library XOR | 0% | adaptive | 16 | 0.473796 | 0.849836 |
| Out-of-library XOR | 10% | adaptive | 16 | 0.476725 | 0.749050 |

Descriptive overconfidence gaps (mean posterior minus mean held-out accuracy):
- In-library, 0% noise: 0.000000.
- In-library, 10% noise: -0.047705.
- Out-of-library XOR, 0% noise: **+0.376040**.
- Out-of-library XOR, 10% noise: **+0.272325**.

At 16 clean answers, the out-of-library adaptive accuracy (0.473796) is below the passive ridge baseline (0.485921), fixed design (0.479167), and passive query baseline (0.482585). At 16 noisy answers, adaptive accuracy (0.476725) is below passive ridge (0.488770), fixed design (0.484782), and passive (0.482992).

## Interpretation

The posterior is normalized over the 112 candidates. When the candidate set is misspecified, normalization does not represent probability that any candidate is correct. The XOR target is outside the library by construction, yet repeated answers can concentrate posterior mass on the least-wrong candidate. The published 16-answer aggregates show a large confidence/accuracy gap and no accuracy advantage over the simple baselines on this out-of-library family.

This is a concrete failure mode for **closed-world confidence**, not proof that all active task identification fails. It supports the pilot's own warning that posterior confidence conditional on a wrong library is not a correctness guarantee.

## Decision

1. Do not report posterior mass as calibrated probability of successful construction.
2. Do not tune a rejection threshold from these same 96 trials or from the test answers.
3. If this separate active-identification track is resumed, require a mismatch detector trained/thresholded on independent validation task families, and report coverage, accepted-task error, in-library false rejection, and performance at a fixed total query budget. Include an explicit abstain outcome; abstention is not successful model construction.
4. Keep this track outside strict H1/H2. It asks target queries and selects a known symbolic candidate; it does not synthesize complete neural-network weights from a source weight population.

## Evidence limitations

- Only the published aggregate `summary.json` was used for exact arithmetic. The full 4,608-row stdout is described by the README but is not committed as a raw artifact in the inspected path.
- No confidence intervals, per-trial calibration, AUROC, Brier score, ECE, or reject threshold can be reconstructed from these aggregate means.
- The Python pilot was inspected statically, not rerun in this audit. No new CPU benchmark score is claimed.
- The XOR task is a designed Boolean synthetic family, not a public real-world benchmark.
- No external dataset, archive, checkpoint or private sample was accessed.

## Relation to ORIGIN's primary hypotheses

- Strict H1: untouched and still blocked by the public checkpoint corpus/provenance gate.
- H2: untouched; this audit does not test weight-space generalization.
- Adaptation / active identification: this audit identifies a closed-world confidence failure in one toy task-library protocol.
- Pruning and distillation: not involved.

## Next discriminating work

Primary ORIGIN work remains obtaining a license- and lineage-verified public checkpoint corpus, then running the frozen strict H1/H2 comparison with held-out task conditions and held-out training lineages. Do not substitute this active-query pilot for H1.

For the optional active-identification track only, a future independent validation experiment may test out-of-library rejection with a threshold frozen on validation task families and evaluated on a distinct test family. It must report coverage and false rejection, and cannot count abstentions as constructed models.
