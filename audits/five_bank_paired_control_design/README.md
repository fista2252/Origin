# Five-bank experiment: paired-control RNG design audit

**Classification:** protocol/reproducibility audit only. No training, target scoring, or H1 evidence.
**Base:** main `6a5cb7d60c7142c099a1cedc4b66fbe724558ca9`.
**Inspected:** historical `CODEX_HANDOFF.md` at `research/codex-handoff-45-46`; main `docs/HANDOFF.md`, `docs/ORIGINAL_HYPOTHESES.md`, `docs/V1_CHECKLIST.md`, Experiment 09 `PROTOCOL.md`, `source.py`, `benchmark.py`; five-bank preflight source and results; covariance seed aggregation audit; strict-H1 corpus and MultiZoo audit branch inventories.

## Question

Does the five-bank preflight's seed plan fully specify a valid paired control design for a future five-bank run?

## Source facts verified

1. Experiment 09's current source fit draws one shared source-input matrix (NumPy seed 3907), constructs relevant and unrelated truths on that same matrix (truth seeds 1103 and 2203), uses one shared minibatch index stream (seed 3209), and initializes the two 12-member populations within one model initialization stream (Torch seed 8869). The random comparator is an unchanged initialization subset; the unrelated comparator is trained on unrelated truths. This gives shared input and minibatch exposure, while random-vs-trained initialization is not a per-donor matched-initialization pair.
2. The five-bank preflight reserves distinct truth seeds 51001–51005, source-input seeds 61001–61005, initialization seeds 71001–71005 and minibatch seeds 81001–81005. It explicitly did not train donors. Its separate source-input stream per bank is appropriate for independence across banks, but the preflight does not define how relevant and unrelated control populations are paired *within* each bank.
3. Experiment 09's target tasks are support-labelled: compiler selection receives target support x/y. This is composition/adaptation, not strict H1 zero-target-information weight synthesis.

## Design correction before confirmatory training

Use a hierarchical RNG design:

- **Across banks:** independent truth, source-input, initialization, minibatch, task, support and query streams. Keep the bank as the top-level experimental unit.
- **Within each bank:** use the same source-input rows and minibatch index schedule for the relevant and unrelated populations, so their training-data exposure is paired. Use distinct truth functions. Record whether initializations are matched or independently drawn; do not silently change this relative to the registered control.
- **Target evaluation:** task/support/query RNG streams must be bank-independent and disjoint from source inputs and the shared diagnostic correlation grid. Do not score on the 10,000-point preflight diagnostic matrix.
- **Analysis:** calculate each method contrast within bank first; summarize five bank-level contrasts. Episodes and donors are nested observations, not independent replicates.

The existing preflight seed ranges can remain as bank-level namespaces, but add separate deterministic within-bank control stream derivation (for example, stable seed pairs recorded in a manifest) and explicit task/support/query namespaces. A single shared evaluation seed is acceptable only for a descriptive common diagnostic grid; confirmatory target queries must be independently generated and hashed per bank/task.

## Frozen acceptance criteria for the *design audit*

Pass if: (a) source code facts above are supported by the inspected source; (b) the preflight explicitly labels initialization/minibatch seeds as reserved only; (c) the design distinguishes cross-bank independence from within-bank pairing; (d) no claim of trained-bank generalization is made.

**Outcome:** pass as an audit; confirmatory experiment remains unrun. No model score is produced.

## Decision

Do not start five-bank training until the bank manifest fixes paired control exposure and all target RNG namespaces. This is not a reason to discard the preflight. It makes its missing design detail explicit. Preserve the original Experiment 09 result unchanged.

## Exact measurements / blockers

The preflight reports 5 distinct truth hashes, 5 distinct source-input hashes, zero exact source-input row overlaps across 10 bank pairs, and 20 distinct reserved seeds. It reports 330 within-bank and 1,440 cross-bank absolute-correlation pairs; median absolute correlations 0.180167 and 0.172957 respectively, maximum cross-bank 0.775011. These are preflight diagnostics, not training outcomes.

No donor networks were initialized or trained; no compiler or target scoring ran. The current session used GitHub source inspection only and had no checked-out repository/PyTorch execution environment. No tests or training measurements are claimed.
