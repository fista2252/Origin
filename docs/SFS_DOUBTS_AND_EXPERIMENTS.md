# ORIGIN SFS: doubts, falsification experiments, and claim boundaries

This document turns the proposed "atoms below weights" idea into falsifiable questions. A pass on one row does not imply the next row.

## Status (22 Dec 2026): closed as a "new substrate" claim

- **Exp 60 (1-D atom suite):** failed all 7 pre-registered gates. Atoms help only inside their source family (D6 and D11 are confirmed as failures).
- **Exp 61 (shared neuron codebook across 50 aligned MLPs):** no shared vocabulary and no low-rank shared subspace in deep layers (D3: the vocabulary grows with every network).
- **What reuse actually comes from:** shared pretraining, which is what the model-library wing exploits.
- **If this is reopened,** start from pretrained models or adapters, not from networks trained from scratch.

## Twelve core doubts

| ID | Doubt / alternative explanation | Discriminating experiment | What would count as evidence |
|---|---|---|---|
| D1 | Atoms may just be weights moved into another container. | Measure complete description length: primitive definitions, graph topology, all numeric constants/parameters, compiler, metadata and runtime. Compare with dense weights and compact program baselines. | A representation advantage survives counting every inference-relevant bit; otherwise it is repackaging. |
| D2 | A shared vocabulary may express tasks only because humans hand-code the graphs. | SFS-001 (this pilot), followed by SFS-002 automatic primitive/graph discovery. | SFS-001 tests expressivity only. Discovery requires held-out tasks with no task-specific hand-authored operation. |
| D3 | The vocabulary may not be computationally complete or may grow with each task. | Add progressively harder functions and modalities; record new primitive definitions required. | A stable bounded vocabulary handles held-out tasks without task-specific primitive additions. |
| D4 | Decomposition may be non-unique. | SFS-003: functionally equivalent networks with hidden-unit permutations, rescalings, alternative widths and architectures. | Equivalent functions map to equivalent/canonical graphs or a well-defined equivalence class. |
| D5 | A graph may fail to preserve the behavior that matters outside observed probes. | SFS-009: compare source and compiled network over held-out inputs, adversarial inputs and distribution shifts. | Pre-registered functional error bounds hold outside decomposition probes. |
| D6 | Shared atoms may be generic labels, not reusable computational mechanisms. | SFS-004: compose primitives into held-out functions not present in source examples; compare to same-budget library and random-graph controls. | Composition generalizes to unseen functions and beats matched controls. |
| D7 | Graph search may be combinatorially intractable. | SFS-005: scale graph depth, branching and vocabulary; measure search nodes, wall time, memory and success rate. | Search cost grows within a pre-registered practical bound. |
| D8 | The decoder may hide target-specific training or optimization. | SFS-007: full information-flow and compute audit; freeze all source/target access and count every optimizer step and parameter. | Target behavior is obtained without unreported target data, updates or hidden trained components. |
| D9 | The system may be ordinary program synthesis or modular programming, not a new substrate. | SFS-008: compare against typed DSL/program synthesis, modular MLPs, hypernetworks, low-rank factorization and conventional compiler baselines. | A measurable capability or efficiency advantage beyond established approaches. |
| D10 | One graph may not compile to different neural architectures without retraining. | SFS-010: compile the same graph to MLP and convolutional realizations; compare function outputs and parameter budgets. | Both implementations meet a frozen equivalence gate without target-specific training. |
| D11 | Atoms may not transfer across modalities because modality-specific operations dominate. | SFS-006: common core plus explicit modality extensions across arithmetic, vision, text and audio. | Shared core contributes measurable utility; report modality-specific additions separately. |
| D12 | A compact graph may be less useful than the original model or slower to execute. | SFS-011: full lifecycle comparison including discovery, compilation, validation, memory, latency, artifact size and inference workload. | Quality-qualified total cost improves over strong matched baselines. |

## Three cross-cutting theoretical risks

1. **Information bottleneck:** compression can discard distinctions that matter on unseen inputs. Use held-out and adversarial functional tests; do not equate probe agreement with functional identity.
2. **Combinatorial explosion:** a small vocabulary can induce an enormous graph space. Measure search complexity, not just final graph size.
3. **Semantic mismatch:** the same named operation can play different contextual roles. Define atoms by typed input/output behavior and contracts, not informal labels such as "memory" or "understanding".

## Experiment sequence

- **SFS-001 — shared expressivity (completed, narrow):** one hand-authored typed vocabulary expresses addition and image rotation. This is not automatic discovery.
- **SFS-002 — automatic discovery (next H2 discriminator):** infer a reusable primitive library and task graphs from input/output traces, with no human task-specific operation labels. Hold out complete tasks. Compare against a generic DSL, symbolic regression and a task-specific program baseline.
- **SFS-003 — canonicalization:** equivalent functions under network symmetries and alternate architectures.
- **SFS-004 — novel composition:** held-out compositions and out-of-grammar functions.
- **SFS-005 — scaling:** graph complexity and search cost.
- **SFS-006 — modality transfer:** shared core versus modality-specific extensions.
- **SFS-007 — leakage audit:** parameters, data, optimization and target information.
- **SFS-008 — strong baselines:** program synthesis, modular networks, hypernetworks, low-rank methods.
- **SFS-009 — neural function extraction:** source-network to graph reconstruction and held-out behavior.
- **SFS-010 — multi-backend compilation:** same graph into different architectures.
- **SFS-011 — lifecycle value:** end-to-end cost and quality.

## Claim ladder

- **Expressivity:** a shared vocabulary can represent more than one task.
- **Discovery:** the system can infer useful atoms/graphs from observations.
- **Reuse:** learned atoms transfer to unseen tasks without task-specific retraining.
- **Construction:** graphs compile into useful executable neural models.
- **Advantage:** the complete pipeline beats strong baselines on quality-adjusted lifecycle cost.

Do not collapse these claims. SFS-001 supports only the first, in a deliberately tiny setting.
