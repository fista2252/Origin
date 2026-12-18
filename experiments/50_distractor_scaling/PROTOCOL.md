# 50 · Compiler robustness to many distractor donors — frozen protocol

Frozen 18 Dec 2026 before any bank is trained or any target is scored.

**Registry check.** No registry row measures a *mixed* bank. Exp 09 scored the compiler on a bank of 12 relevant donors and, separately, on a bank of 12 unrelated donors (`unrelated_compiler`); exp 47 replicates that across banks. What is new here is only: relevant donors plus K irrelevant donors in the *same* candidate pool, and how support-only exhaustive selection degrades as K grows. Exp 09 statistics are not re-audited.

**Track.** Support-labelled composition (32/64 target labels). Not strict H1.

## Question
When the exp 09 bank of 12 relevant donors is padded with K trained but irrelevant donors (K ∈ {0, 12, 36}), how often does exp 09's unchanged support-only exhaustive search (arity ≤ 3, LOO × complexity multiplier, ridge λ = 0.001·n) still pick the exact true donor group, and how much does query NMSE degrade?

## Design
Three independent "worlds" w ∈ {0, 1, 2}; the world is the unit of analysis.

| w | relevant truth seed | distractor truth seeds (12 donors each, nested order) | source-input / init / minibatch seeds | task seeds |
|---|---|---|---|---|
| 0 | 1103 | 2203, 7103, 7203 | 3907 / 8869 / 3209 for the first 24 (exact `source.train()` from exp 09, run on CPU); extra 24 donors: 3907 / 9869 / 9209 | 40109, 40111 (identical exp 09 pair/triple episodes) |
| 1 | 5101 | 5102, 5103, 5104 | 5907 / 5869 / 5209 | 41109, 41111 |
| 2 | 6101 | 6102, 6103, 6104 | 6907 / 6869 / 6209 | 42109, 42111 |

- Donors: exp 09 recipe unchanged (8→224→224→224→1 GELU, 24,576 source inputs, 640 AdamW steps of 256, lr 0.002 with ×0.4 at 400/560, wd 1e-4). Each donor is trained only on its own truth function's labels. Truth functions are exp 09's `truths(x, seed)` family.
- Worlds 1–2: all 48 donors trained jointly in one ParallelMLP (independent weights, shared minibatch schedule) with the listed seeds. World 0: the 24-donor exp 09 bank is retrained on CPU with `source.train()` (not bit-identical to the original GPU bank), and 24 extra distractors are trained with the same recipe.
- Bank for level K: donors 0–11 (relevant) followed by the first K distractors (K=12: first distractor seed; K=36: all three). Nested.
- Targets: exp 09's pair and triple families (12 test groups each after 4 reserved, split seeds 1553/1559, link groups excluded, link family not scored), two task seeds per group → 48 episodes per world per support size. Target generation code is exp 09's `episodes()` with the relevant truth seed and the task seeds substituted. Supports 32 (first 32 of 64) and 64; 1,024 query points.
- Compiler: exp 09 `compiler.solve` and `candidates(12+K)` unchanged — exhaustive over all 1-, 2-, 3-subsets. At K=36 that is 48 + 1,128 + 17,296 = 18,472 candidates, solved in one batched pass per arity; tractable, so **no cap on arity or K is needed**.

## Metrics (per world, per K, per support size, 48 main episodes)
- Exact-group recovery rate (selected tuple == true group).
- Distractor intrusion rate (any selected index ≥ 12).
- Median and mean query NMSE; count with NMSE < 0.05.
- Paired per-episode NMSE difference (K vs K=0), median.

## Gate (pre-registered)
- **Primary:** at 64 labels, exact-group recovery at K=36 ≥ 0.80 × exact-group recovery at K=0, in each world.
- **Secondary:** at 64 labels, count of episodes with NMSE < 0.05 at K=36 ≥ 0.80 × the K=0 count, in each world.
- **PASS** = primary and secondary hold in 3/3 worlds. **PARTIAL** = primary holds in 3/3 but secondary fails in some world, or primary holds in exactly 2/3. **FAIL** = otherwise.
- 32-label results and K=12 are reported descriptively, no gate.

## Baselines / references
K=0 (exp 09's setting) is the reference. Each world's K=0 row is the baseline for that world's K=12/K=36 rows.

## Claim boundary
A pass shows that support-only exhaustive donor selection in this synthetic grammar tolerates up to 3× as many irrelevant trained donors as relevant ones. It says nothing about larger banks, distractors that are near-duplicates of relevant donors, real checkpoints, or strict H1.
