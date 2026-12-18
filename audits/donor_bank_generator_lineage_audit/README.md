# Donor-bank generator and lineage audit

**Date:** 2026-12-16  
**Scope:** static source/protocol audit of main commit `6a5cb7d60c7142c099a1cedc4b66fbe724558ca9`; no model training or target scoring.

## Finding

Experiment 09 has twelve independently parameterized and optimized donor networks in each bank, but those twelve functions are not twelve independently sampled task families.

In `experiments/09_donor_compiler/source.py`, `train()` constructs the relevant bank as `truths(x, 1103)` and the unrelated bank as `truths(x, 2203)`. Within `truths()`, one seeded RNG samples a single `directions` tensor of shape (8, 12, 4) and four coefficient vectors for all twelve donor functions. Thus each bank is one draw of a shared procedural function generator with twelve output channels. The donor networks are separately parameterized and optimized, but their target functions share the same generator-level draw. They also share the same 24,576 input observations and minibatch index stream within a bank.

The initialization is also one deterministic stream (`torch.manual_seed(8869)`) used to initialize the batched 24-network module. Individual branches receive distinct parameter draws from that stream, but there are no independently seeded bank-level replications.

The benchmark then repeatedly composes subsets of the same twelve relevant donor functions. The 24 pair episodes, 24 triple episodes and 16 link episodes at each support budget are not independent source-population replications. Task seeds and support/query draws diversify target episodes, not the underlying donor bank.

## Consequence

The reported 96/96 in-grammar success remains valid evidence for composition within this particular procedural donor bank and target grammar, subject to the original protocol. It does **not** establish robustness across independently generated donor populations, unrelated task generators, or independently sampled source lineages. The previous leave-one-task-group-out audit cannot fix this: removing a composition group still leaves the same generator-level draw.

This is a provenance/experimental-unit limitation, not evidence that the measured rows are fabricated or that the compiler does not work in its stated domain. Nor does it establish that the twelve donor functions are identical; they are distinct functions generated jointly by one shared recipe draw.

## Exact source facts

- Relevant truth generator seed: `1103`; unrelated truth generator seed: `2203`.
- One input matrix: 24,576 rows, seed `3907`, shared across all 24 donors.
- One batched initialization stream: seed `8869`.
- One minibatch index stream: seed `3209`, shared across the batched donor training loop.
- Twelve donors per truth-generator draw; 640 optimization steps.
- The two task seeds `40109` and `40111` generate target episodes; they do not resample donor-bank truth generators.

## Next discriminating experiment (freeze before scoring)

Generate at least **five independently seeded donor-bank populations** (not merely five optimizer seeds on the same twelve functions). For each bank:
1. Independently sample the complete truth-generator draw, source input stream, and donor initialization.
2. Train the same twelve donors with the same architecture, observation count, optimizer, updates, and compute budget.
3. Keep all donors from one bank in a single partition; never split donors from one procedural draw across train and test populations.
4. Create fresh held-out composition groups and target coefficients for each bank.
5. Compare the frozen compiler against unchanged random donors, unrelated trained donors, single-donor retrieval, donor-RBF, cubic kernel, and the best established support-only baseline under identical support/query data.
6. Report paired per-task metrics but compute uncertainty at the **bank** level. The primary unit for generalization is the independently generated bank, not the task episode or donor scalar.
7. Predeclare pass criteria: compiler beats the strongest nonprivileged baseline in at least four of five held-out banks; median bank-level relative NMSE improvement >=10%; no bank has >50% degradation; all exported models reload and match predictions. These are proposed criteria for the new experiment, not retrospective claims.

This remains a few-shot, target-labelled composition experiment. It is adaptation/assembly, **not strict H1**. A separate H1 test still requires a generator that emits target weights without target labels, target anchors, target probes, or target updates.

## Reproduction

From repository root, run:

```sh
python audits/donor_bank_generator_lineage_audit/audit.py
python -m unittest audits.donor_bank_generator_lineage_audit.test_audit -v
```

The audit intentionally checks the source-generation declarations, not benchmark outcomes. It is a static provenance guard and does not replace a new five-bank experiment.
