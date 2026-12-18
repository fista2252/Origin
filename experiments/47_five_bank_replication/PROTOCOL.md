# 47 · Five-bank replication of the exp 09 donor compiler — frozen protocol

Frozen 18 Dec 2026, before any bank is trained or any target is scored. Seeds are the ones frozen in `audits/five_bank_hierarchical_rng/seed_plan.py`.

**Question.** Is experiment 09's result (trained donors beat random and unrelated donors at support-labelled composition) a property of one lucky donor bank, or does it hold across independently drawn banks?

**Track.** Support-labelled composition/adaptation. This is not strict H1: the compiler sees 32 or 64 labelled target points.

## Design

Five banks, b = 0..4. Each bank reuses the exp 09 code unchanged (`source.py`, `compiler.py`, `benchmark.py`, `opus_*.py`), with only the seeds and the paired-initialisation change below.

- Relevant truths from `TRUTH_RELEVANT[b]`; unrelated truths from `TRUTH_UNRELATED[b]`.
- One source-input matrix (24,576 rows) from `SOURCE_INPUTS[b]`, shared by both arms.
- Torch initialisation from `INITIALIZATION[b]`. The 12 unrelated networks start from a copy of the 12 relevant networks' initial weights (paired, as the hierarchical RNG audit requires). The random-donor arm is that shared initial state.
- One minibatch schedule from `MINIBATCH_SCHEDULE[b]`, shared by both arms. Same budget as exp 09: 640 AdamW steps of 256.
- Target groups: pair, triple and link families with exp 09's counts (12, 12, 8 test groups after 4 reserved), shuffled with `default_rng([TASK[b], family])`. Two task draws per group. Coefficients from `TASK[b]`, support inputs from `SUPPORT[b]`, query inputs from `QUERY[b]`.
- Every exp 09 method is scored unchanged, including the support-only MLP and the kernel baselines.

## Analysis (bank is the unit)

For each bank, support size n ∈ {32, 64} and the main families (pair + triple, 48 episodes per bank), compute the median paired NMSE difference (baseline − trained_compiler).

**Primary gate.** The trained compiler beats both `random_compiler` and `unrelated_compiler` (median paired difference > 0) in 5 of 5 banks at both support sizes. With five banks the one-sided exact sign test gives p = 1/32 ≈ 0.031 per comparison. Any bank with a non-positive difference fails the gate, and that is reported as a failure.

**Secondary, descriptive.** The number of banks (out of 5) in which the trained compiler beats each other non-privileged baseline. Also per-bank median NMSE, episodes below NMSE 0.05, exact group matches, and the link stress family. No pooled-over-episodes p-values.

**Claim boundary.** A pass shows that the exp 09 effect replicates across five independent synthetic banks within this task distribution. It says nothing about real models, other architectures or zero-shot synthesis.
