# 50 · Compiler robustness to many distractor donors

**Question.** Exp 09's donor compiler picks donors from a bank of 12 relevant donors. Here the bank is padded with K trained donors that have nothing to do with the target (K = 0, 12, 36). Does the unchanged support-only exhaustive search (arity ≤ 3) still find the exact true donor group, and does query NMSE get worse? Protocol frozen in `PROTOCOL.md` before any run. Track: support-labelled composition with 32 or 64 target labels, so this is **not strict H1**.

**What is new compared with the registry.** Exp 09 and exp 47 score a bank of relevant donors and a bank of unrelated donors separately. Neither puts both kinds in one candidate pool. That mixed pool is the only new part here.

## What ran
- `python run.py 0; python run.py 1; python run.py 2`, then `python analyze.py`. CPU only (`CUDA_VISIBLE_DEVICES=""`, one thread). torch 2.14.1+cu126 (CPU), numpy 2.5.5. Full log in `run.log`.
- Three independent worlds (the world is the unit of analysis). Each world has 12 relevant donors and 36 distractor donors, with its own truth, input, initialisation and minibatch seeds. All 48 donors are trained with the exp 09 recipe. World 0's first 24 donors come from exp 09's own `source.train()`, re-run on CPU. Probe NMSE medians are relevant 0.0029 / 0.0028 / 0.0033 and distractor 0.0028 / 0.0029 / 0.0029, so the distractors are fitted as well as the relevant donors. Training took 300–390 s per world.
- Targets are exp 09's pair and triple episodes: 12 groups × 2 task seeds × 2 families = 48 per world per support size. World 0 uses exactly exp 09's tasks. The compiler is exp 09's `compiler.solve` and `candidates` without changes. At K=36 it searches all 18,472 subsets of size 1–3 exhaustively, with no cap. Median fit time at 64 labels is 0.013 s at K=0, 0.14 s at K=12 and 1.2 s at K=36.
- Raw data: `results_world{0,1,2}.csv` (864 rows). Summary: `summary.json`. Per-donor probe NMSE: `world*/probe_nmse.json`. The trained banks are in `world*/bank48.pt` (19 MB each, do not commit).

## Results (48 episodes per cell; exact count shown as total (pair/24, triple/24))

| world | labels | K | exact group | distractor in selection | NMSE < 0.05 | median NMSE | mean NMSE |
|---|---|---|---|---|---|---|---|
| 0 | 64 | 0 | 48 (24, 24) | 0 | 48 | 0.0064 | 0.0069 |
| 0 | 64 | 12 | 46 (22, 24) | 2 | 48 | 0.0064 | 0.0070 |
| 0 | 64 | 36 | 46 (22, 24) | 2 | 48 | 0.0065 | 0.0070 |
| 1 | 64 | 0 | 48 (24, 24) | 0 | 48 | 0.0064 | 0.0078 |
| 1 | 64 | 12 | 48 (24, 24) | 0 | 48 | 0.0064 | 0.0078 |
| 1 | 64 | 36 | 47 (23, 24) | 1 | 48 | 0.0064 | 0.0079 |
| 2 | 64 | 0 | 48 (24, 24) | 0 | 48 | 0.0058 | 0.0064 |
| 2 | 64 | 12 | 48 (24, 24) | 0 | 48 | 0.0058 | 0.0064 |
| 2 | 64 | 36 | 47 (23, 24) | 1 | 48 | 0.0062 | 0.0064 |
| 0 | 32 | 0 | 43 (19, 24) | 0 | 48 | 0.0075 | 0.0085 |
| 0 | 32 | 12 | 41 (17, 24) | 3 | 48 | 0.0075 | 0.0087 |
| 0 | 32 | 36 | 39 (15, 24) | 7 | 48 | 0.0075 | 0.0087 |
| 1 | 32 | 0 | 43 (19, 24) | 0 | 48 | 0.0072 | 0.0096 |
| 1 | 32 | 12 | 43 (19, 24) | 0 | 48 | 0.0072 | 0.0096 |
| 1 | 32 | 36 | 37 (13, 24) | 6 | 48 | 0.0077 | 0.0109 |
| 2 | 32 | 0 | 44 (20, 24) | 0 | 48 | 0.0069 | 0.0075 |
| 2 | 32 | 12 | 42 (18, 24) | 3 | 48 | 0.0070 | 0.0077 |
| 2 | 32 | 36 | 35 (11, 24) | 10 | 48 | 0.0072 | 0.0080 |

In every world, support size and K, the median paired NMSE difference against K=0 is +0.00000. In most episodes the selection is the same as at K=0.

**Gate (frozen):** primary requires exact recovery at K=36 ≥ 0.8 × exact recovery at K=0, at 64 labels. The worlds give 46/48, 47/48 and 47/48 against 48/48, so it holds in 3/3. Secondary requires the count of episodes with NMSE < 0.05 at K=36 ≥ 0.8 × the K=0 count, at 64 labels. All worlds give 48/48 against 48/48, so it holds in 3/3. **Status: PASS.**

## What the failures look like
- Every one of the 71 non-exact selections across all 864 rows is a **strict superset** of the true group: the true pair plus one extra donor, picked as a triple. There is no case where the search lost a true donor or replaced one.
- Triple targets are recovered exactly in every cell (24/24). This partly follows from the arity cap: a triple cannot be over-selected when the search stops at size 3. Triple robustness here therefore says nothing about a search that allows larger groups.
- Distractors hurt mainly at **32 labels**: pair exact recovery falls from 19, 19 and 20 of 24 at K=0 to 15, 13 and 11 of 24 at K=36. Distractor intrusions rise from 0 to 7, 6 and 10 of 48. The 0.12-per-term complexity multiplier does not fully stop a spurious third donor when n=32 and there are about 17k triples. Prediction quality is barely affected: the extra term gets a small coefficient, and the worst intruded episode has NMSE 0.046.

## Caveats
- The secondary gate saturated: every cell has 48/48 below 0.05, so it could not tell the conditions apart. The primary gate was also loose, because K=0 is at ceiling (48/48) at 64 labels. The 32-label numbers are the informative part, and they were descriptive only, not gated.
- Three worlds is a small sample. The distractors come from the same truth-function family as the relevant donors, trained on independent truths. They are not near-duplicates of relevant donors and not adversarial. Correlated or near-duplicate distractors could do much worse.
- World 0's bank was retrained on CPU, so it is not bit-identical to the original GPU bank in exp 09. K=0 in world 0 gives 48/48 exact at 64 labels and 43/48 at 32 labels.
- Bank sizes go up to 48 donors only. Search cost grows as C(N,3); a bank of about 200 donors would need about 1.3M candidates per fit and would need pruning.

## Claim boundary
Within exp 09's synthetic grammar, exhaustive support-only selection at 64 labels tolerates three times as many irrelevant trained donors as relevant ones: at most 2 of 48 groups lost, and no meaningful change in NMSE. At 32 labels the selection starts adding spurious third donors. This is a robustness property of the composition compiler. It is not evidence for strict H1, for real checkpoints, or for larger or adversarial banks.

## Deviations
None. The code ran once, as frozen.
