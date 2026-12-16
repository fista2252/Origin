# H1 information-boundary and protocol-consistency audit

Date: 2026-12-16. Scope: read-only cross-document audit of the original H1 proposal, its Stage 1/2 experimental protocol, the main V1 checklist, the historical `research/codex-handoff-45-46/CODEX_HANDOFF.md`, current research handoff additions, and Experiment 09's frozen protocol. This is a specification audit, not a model-performance experiment.

## Finding

The repository uses several phrases that can be read as contradictory:

- Original H1 asks whether heterogeneous auxiliary weights improve zero-update target synthesis at equal target-family exposure and compute.
- The original Stage 2 protocol explicitly allows the target-family checkpoint zoo to be used during generator training, and requires the same target source lineages in arms A, B and C.
- The strict inference boundary forbids a target-specific reference checkpoint, target examples, target-evaluation-guided search, recalibration or gradient refinement when generating a held-out target.
- Some later handoff summaries compress this into "no target anchors" or "no target information", which can be misread as forbidding all target-family training-population exposure.

These are different information stages. The original H1 is not a claim that the generator has never seen any model from the target family. It tests whether adding heterogeneous auxiliary populations improves the generator after matching target-family exposure. The generated *test target* must remain held out by task condition and training lineage. At inference, only the predeclared architecture/task descriptor and fixed generator are available; no target-specific checkpoint, target examples, labels, probes, test scores, or adaptation is allowed.

## Canonical terminology

1. **Population exposure (training time):** source checkpoints and their lineages used to train the generator. H1 deliberately matches target-family population exposure across arms, then varies auxiliary population composition.
2. **Target-instance information (generation time):** any checkpoint, example, label, probe response, score, optimizer state, or validation/test feedback specific to the held-out target instance. Strict zero-update synthesis excludes this.
3. **Descriptor information (generation time):** predeclared architecture schema and task descriptor allowed by the protocol. It must not encode target weights, hidden labels, analytic target coefficients unavailable by design, or query outcomes.
4. **Evaluation information:** held-out target queries/labels are used only by the evaluator after the complete generated state has been frozen and hashed.

Therefore "no target anchors" should mean **no target-instance anchor at generation**, not "no target-family checkpoint was ever present in the generator's training population." If a study instead excludes every target-family checkpoint from generator training, label it a stricter zero-target-family-exposure ablation, not the canonical H1 comparison.

## Required H1 comparison

- A: target-family source zoo only.
- B: the identical target-family lineages/exposure plus heterogeneous auxiliary lineages.
- C: identical target-family exposure plus architecture-matched random/untrained or structure-destroyed auxiliary controls.
- D (optional): additional independent target-family lineages to separate auxiliary diversity from simply adding more target-family models.
- Match generator architecture/capacity, optimizer, update schedule, total compute, source filtering, sampler, validation budget and synthesis interface.
- Report the exact target exposure and auxiliary exposure, total scalar/token/FLOP budgets, and any masked or replayed slots. The original proposal itself notes A1 and A2 are distinct controls: A1 preserves B's target exposure while masking auxiliary loss slots; A2 replaces auxiliary slots with target replays. Do not call either alone a fully matched control.
- Hold out both task conditions and source training lineages. All epochs/snapshots/finetunes sharing a parent remain in one lineage partition.
- At generation, input only the predeclared descriptor and architecture contract. No target checkpoint, support set, query probes, target validation score, BatchNorm recalibration, head fit, gradient update, pruning, or teacher outputs.
- Freeze complete output weights/buffers before evaluation. Run retrieval, valid aligned interpolation/model soup, conditional PCA/ridge, architecture-appropriate random initialization, and separately trained target reference controls.
- Report all unconditional samples, not best-of-N. Measure functional quality and nearest-source/interpolant novelty after valid symmetry handling.

## Taxonomy guardrail

| Procedure | Correct label | Strict H1? |
|---|---|---|
| Generator emits complete target tensors from permitted descriptor and learned source population | Weight-only synthesis | Yes |
| Uses target checkpoint, examples, labels, probes, calibration, fitted head or updates | Adaptation / target-conditioned generation | No |
| Removes weights/channels/neurons from an existing model | Pruning/compression | No |
| Trains student to match teacher logits/features/outputs | Distillation | No |
| Selects nearest checkpoint or interpolates source weights | Retrieval / model soup baseline | Baseline, not generator |
| Reuses target-family checkpoints during generator training, identically in A/B/C, but no held-out target-instance information at generation | Population-level H1 exposure | Yes, canonical H1 |

Experiment 09 remains few-shot donor composition/adaptation: it consumes 32/64 target labels, selects donors and fits a target-specific interaction head. It is not H1 evidence. Experiments 45–46 remain teacher-function approximation/compression, not H1. Covariance pruning/compression remains separate and its tested gate failed.

## Decision and limitations

- H1 remains unsupported, not disproven.
- The prior negative heterogeneous pilot remains evidence against that specific synthetic protocol; it does not resolve the canonical matched-population question.
- The public CIFAR sample remains uncertified: archive bytes/checksum, record-level license and independent training lineage mapping are still missing. No archive or model files were downloaded in this audit.
- No model training, benchmark scoring, or local test execution occurred. GitHub connector access allowed source/protocol inspection and documentation publication only; there is no local checkout/runtime in this execution context.
- Do not launch the decisive H1 score until the corpus passes the strict lineage/license/schema gate.

## Next discriminating experiment

First establish a provenance-valid public corpus. Then freeze a small, same-architecture H1 comparison with at least five source training lineages and three held-out target lineages, disjoint by parent/run rather than checkpoint filename. Use at least five independent generator seeds. Compare A/B/C and the mandatory retrieval, aligned interpolation, PCA/ridge baselines. Score the same held-out target conditions and query sets; compute paired uncertainty over target lineages and generator seeds separately. The H1 gate remains the original practical criterion: heterogeneous B must improve held-out zero-update NMSE by at least 10% over both target-only A and matched random/structure-destroyed C, with paired uncertainty supporting a positive gain and replication on a second independently designed target family. Any descriptor or source-population change after freeze requires a new protocol version.

## Reproduction / source references

- `docs/ORIGINAL_HYPOTHESES.md`: formal H1, strict information boundary, Stage 1/2 controls and proposed gates.
- `docs/V1_CHECKLIST.md`: integrated V1 quality/breadth/lifecycle criteria.
- `experiments/09_donor_compiler/PROTOCOL.md`: frozen few-shot donor composition protocol (explicitly not H1).
- `docs/RESEARCH_REVIEW.md`: historical self-critical assessment and unresolved leakage-free composition check.
- `research/codex-handoff-45-46/CODEX_HANDOFF.md`: historical review handoff; retain its negative evidence and caveats.
