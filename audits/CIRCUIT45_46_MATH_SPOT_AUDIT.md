# Independent mathematical spot-audit: experiments 45–46

Date: 16 December 2026  
Base: research/codex-handoff-45-46 @ 5cfcec27958cac4e5776be870a4addf64e279507  
Scope: source-level review plus independent numerical spot checks of the published analytic ReLU Gram and greedy subset routine. This is NOT a full reproduction of the training study.

## Frozen source reviewed

- `experiments/45_46_circuit_analysis/PROTOCOL.md`
- `circuit.py`, `test_circuit.py`, `README.md`, `REPRODUCE.md`, `FREEZE.sha256`

The protocol explicitly limits the result to zero-bias shallow ReLU function approximation under an isotropic Gaussian input model. It is not strict H1/H2 weight-only synthesis. The CNN compilation is an exact architectural unrolling, not compression: the report records 1,024 original CNN parameters versus 28,426 stored dense scalars (6,754 nonzero).

## Independent numerical checks

I transcribed the published `relu_gram` formula and greedy `choose` routine into a clean Python session and checked the three mathematical assertions in `test_circuit.py`:

1. Analytic Gram entries for orthogonal, opposite and positively collinear 2-D vectors matched the closed forms. Absolute discrepancies: 0, 0, 1.9490859162596877e-17, 0.
2. Greedy selection on the three-vector redundancy fixture selected indices [0, 2].
3. The resulting regularized subset-fit residual was exactly 0.0 in float64 for that fixture.

These are spot checks of the mathematical core, not an execution of the repository's unittest file and not a rerun of its four-seed benchmark. The source code also contains a CNN compile equivalence test, but that test was not rerun in this audit.

## Reconciliation with frozen gate

The published README reports width-32 mean held-out logit NMSE:
- MLP: analytic 0.017791; magnitude-refit 0.069216; uniform-noise 0.027321.
- CNN: analytic 0.236165; magnitude-refit 0.635523; uniform-noise 0.256794.

The protocol requires at least 95% of teacher balanced accuracy above chance in BOTH architectures. The README reports MLP 96.30% vs teacher 96.77%, but CNN 84.01% vs teacher 95.97%; its chance-adjusted retention is about 86.1%, below the gate. Therefore the overall frozen gate remains FAILED. The MLP result is a dataset- and architecture-specific compression result; the CNN result is not parameter compression relative to the original compact CNN.

## Interpretation

- Mathematical identity: the Gaussian ReLU Gram expression is the known arc-cosine kernel expectation for isotropic Gaussian inputs.
- Numerical spot result: the three small analytic checks above passed.
- Empirical result: only the four-seed digits benchmark values already reported by the branch; not independently reproduced here.
- Unsupported generalization: any claim of universal functional compression, cross-dataset robustness, or strict weight-only task synthesis.

## Blockers / limitations

- Full raw rows, trained weights and exports are described as being in a companion ZIP, but they are not present in the inspected branch tree. This audit did not have that archive mounted.
- No fresh teacher training, compression benchmark, held-out dataset or standalone model replay was performed.
- The source freeze hashes are recorded in `FREEZE.sha256`; this audit reviewed their declarations but did not independently download and hash all five files in a local checkout.

## Decision and next discriminating test

Keep 45–46 archived as a failed-gate, narrow function-approximation result. Do not repeat the same Gaussian-domain benchmark. A genuinely distinct next test should evaluate a source-only, weight-derived metric under a non-isotropic / dataset-relevant input distribution on a second public dataset, with a strict separation between: (a) weight-only selection, (b) data-free pruning, (c) calibration-based pruning, and (d) distillation. Include random and magnitude controls at identical width and report end-to-end cost. This still does not test H1; H1 requires lineage-disjoint source checkpoint populations and complete target-weight synthesis with no target anchors or target examples.
