# ORIGIN public-corpus gate review — 18 December 2026

## Decision

No strict-H1 training experiment was scored in this session. The available execution environment could read GitHub through the repository connector but could not clone the repository or execute its experiment code: `git ls-remote https://github.com/fista2252/Origin.git HEAD` failed with DNS resolution error (`Could not resolve host: github.com`). No public checkpoint weights were materialized locally through an approved route, so fabricating a CPU result or treating metadata-only inspection as a model experiment would be invalid.

This review instead reconciles the historical handoff with the current research-branch inventory and specifies the next admissible gate.

## Sources inspected

- `research/codex-handoff-45-46/CODEX_HANDOFF.md` (blob SHA `69a639121938c45550a308fb8394edc8661b11c6`).
- Main `docs/HANDOFF.md` and `docs/ORIGINAL_HYPOTHESES.md`.
- Live research branch search (60 branches returned; no further page).
- Branch handoffs on `research/canonical-pair-audit-protocol`.
- `docs/JOURNEY.md` snapshots on the covariance, five-bank, 45–46, H1-corpus, and CIFAR-provenance audit branches.

## Reconciliation

The 15 December handoff's 16 December ledger is stale as an operational queue: it says the next action is to rerun the pair median/bootstrap audit. Subsequent branch inventory already includes:

- `research/pair-bootstrap-independent-rerun`
- `research/pair-bootstrap-reproduction-audit`
- `research/experiment09-exact-paired-inference-audit`
- `research/five-bank-seed-preflight`
- `research/five-bank-paired-control-design-audit`
- `research/covariance-pilot-independent-gate-audit`
- `research/covariance-pilot-seed-aggregation-audit`
- `research/strict-h1-corpus-gate-audit`
- `research/cifar-sample-lineage-provenance-audit`
- `research/45-46-independent-repro-audit`

Branch names alone do not establish that the five-bank experiment ran or passed. The handoff itself correctly says pinned branch reports require artifact/protocol verification. The canonical pair handoff explicitly supersedes the old bootstrap to-do with independent donor-bank replication after statistical reproduction. The recent bootstrap work in the conversation is therefore not a new H1 result.

The visible `docs/JOURNEY.md` content is identical across several audit branches and still carries an earlier saturating-head next step. It should not be mistaken for evidence that later audit branches executed that experiment. The branch-specific audit artifacts must be read directly before claiming completion.

## Scientific classification

- Experiment 09: few-shot donor composition with a fitted interaction/readout head. **Adaptation**, not weight-only synthesis.
- Pruning/covariance experiments: compression or function approximation from an existing trained model. **Pruning/approximation**, not generation of an unseen target model.
- Distillation tracks: student fitting from teacher behavior. **Distillation**, not weight-only synthesis.
- Strict H1 remains: complete executable target weights generated with no target anchors, examples, labels, gradients, updates, or refinement. Unsupported, not disproven.
- H2 architecture/topology construction remains open and distinct from parameter generation.

## Next discriminating experiment (not executed)

Before any new model scoring, resolve the data gate:

1. Produce a machine-readable public checkpoint manifest with repository/model ID, exact revision, architecture/config, parameter file URLs, license, source lineage/parentage, task and training-data provenance where public, file size, checksum, and retrieval status.
2. Exclude checkpoints with inaccessible weights, unclear license, unknown lineage, or unsafe remote execution requirements. Metadata-only records do not count as available weights.
3. Select at least three independently trained lineages in one tractable common architecture family first. Do not claim cross-modality coverage from a mixed metadata catalog.
4. Freeze lineage-disjoint train/validation/test splits before weight download or scoring; keep target task conditions disjoint.
5. Compare homogeneous vs heterogeneous generators at matched target-family checkpoint exposure and compute, plus nearest-checkpoint retrieval, aligned interpolation/model soup, PCA/ridge/statistical generator, and random initialization. A conventionally trained target is a reference, not a zero-update competitor.
6. Strict synthesis must emit a complete loadable target state and be scored without target data or any post-generation fitting. Record failures, exact hashes, inference tests, and all lifecycle costs.

**Stop condition:** if fewer than three independently trained, licensed, weight-accessible lineages survive the manifest audit, do not train a generator. Report the corpus as insufficient and expand the public-corpus search instead.

## Resource and integrity record

- No paid compute, cloud jobs, external spending, private samples, secrets, or untrusted model code.
- No experiment scores were produced.
- Repository write is isolated to this new research branch.
- Main baseline SHA observed in the handoff and used as branch base: `6a5cb7d60c7142c099a1cedc4b66fbe724558ca9`.
- Runtime blocker: outbound DNS to github.com unavailable from the execution container; GitHub connector read/write remained available.
