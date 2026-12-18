# Five-bank hierarchical RNG audit

**Classification:** protocol/reproducibility audit; no donor training or target scoring.
**Base:** main `6a5cb7d60c7142c099a1cedc4b66fbe724558ca9`.
**Question:** Does the previous paired-control seed plan fully distinguish the two truth populations inside each bank?

## Finding

No. The paired-control audit reserved one truth seed per bank, while requiring distinct relevant and unrelated truth functions. A single truth seed per bank does not, by itself, specify two independently reproducible truth populations. Its `seed_plan.py` also reserved one initialization seed per bank without spelling out the intended paired initialization operation. This is an underspecified protocol, not evidence that prior numerical results are wrong.

## Corrected hierarchical design

For each bank b in 0..4:

- Draw relevant truth functions from `truth_relevant[b]` and unrelated truth functions from `truth_unrelated[b]`; these are distinct seeds.
- Generate one source-input matrix from `source_inputs[b]` and use that exact matrix for both populations within the bank.
- Initialize corresponding relevant/unrelated donor architectures once from `initialization[b]`, then clone the identical initial state before training. The trained arms differ in truth labels, not initial values.
- Generate one minibatch permutation schedule from `minibatch_schedule[b]` and apply it to both arms, preserving paired optimization exposure.
- Generate bank-specific task, support and query streams. Never reuse the shared diagnostic grid for confirmatory query scoring.

Thus truth functions differ within bank; inputs, initial parameter tensors and minibatch schedule are paired within bank; all stochastic streams are independent across banks. Hash every generated truth array, input array, initial state, minibatch schedule, task specification, support array and query array in the run manifest. Record library versions and deterministic-kernel settings.

## Frozen seed namespaces

See `seed_plan.py`: five values in each of eight namespaces (40 distinct integers). Diagnostic seed 91001 is isolated. The seed plan is fixed before any score is generated.

## Analysis and claim boundary

The bank is the independent inferential unit. First calculate each method contrast within each bank; report all five contrasts, their median and range. Donors and target episodes are nested observations, not independent replicates. Five banks are still a small pilot; do not overstate precision.

This is the support-labelled composition/adaptation track because the compiler receives target support x/y. It is not strict H1. Strict H1 separately requires zero target examples/anchors/refinement at synthesis and a matched homogeneous-versus-heterogeneous weight-only comparison with retrieval, aligned interpolation and statistical generation baselines.

## Audit checks

- 40 unique seeds across eight namespaces.
- Separate relevant and unrelated truth seeds for every bank.
- Shared within-bank source-input, initialization and minibatch seeds encode pairing.
- Bank-specific task/support/query streams.
- Diagnostic seed does not collide with any confirmatory namespace.

The local namespace assertions passed. No PyTorch initialization, donor training, compiler execution, or target scoring was performed. The next action is to implement and hash the full bank manifest before training; this audit alone is not a confirmatory result.
