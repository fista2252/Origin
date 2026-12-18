# Exp 52 — Weight-space merging vs function-space composition

**Gate: FAIL** (pre-registered in `PROTOCOL.md`; addendum added after a smoke test on non-registered seed 1, gate unchanged).

## Question
Can donors fine-tuned from ONE shared base be combined in weight space (task arithmetic θ = θ0 + Σ c_k τ_k, one merged network) as well as in function space (run donors separately, combine outputs)?

## What ran
`CUDA_VISIBLE_DEVICES="" python run.py` (CPU, 1 thread, torch 2.14 / numpy from `summary.json`, wall 489 s). Seeds 101, 202, 303. Per seed: 12 exp-09 `truths()` sources (seed-derived truth seed), 8→64→64→1 GELU MLPs, zero readout at the base so f_base ≡ 0. Bases: `pre` (trunk pretrained on unrelated-source mean, donors fine-tuned lr 1e-3), `rand` (random trunk, lr 1e-3), `pre_lowlr` (exploratory, post-smoke: lr 1e-4). 8 tasks per family (lin2, lin3, prod, tanh), support 32/64, query 1024, no label noise. Raw rows: `results.csv`; per-seed medians, donor probe NMSE and trunk drift: `summary.json`; log `run_log.txt`.

## Results (median query NMSE per seed; linear = lin2+lin3, 16 tasks)

Primary (base `pre`, linear, zero-shot): ws_zs vs fs_zs

| seed | ws_zs | fs_zs | ratio | pass (≤2x) |
|---|---|---|---|---|
| 101 | 1.240 | 0.0045 | 275 | no |
| 202 | 1.216 | 0.0049 | 247 | no |
| 303 | 0.816 | 0.0046 | 176 | no |

Other conditions, primary ratio: `rand` 134 / 208 / 158; `pre_lowlr` (exploratory) 11.3 / 9.8 / 9.2 — but there fs_zs itself degrades to ~0.09 because donors are under-trained (probe NMSE ~0.08), and ws_zs is still 0.77–1.01.

Linear tasks, n=32, base `pre` (seed 101 / 202 / 303):
- ws_fit (support-fit merge coefficients): 0.471 / 0.607 / 0.503
- fs_fit (ridge on donor outputs): 0.0051 / 0.0059 / 0.0053
- retr (best single donor): 0.381 / 0.438 / 0.473
- scratch (support-only MLP): 0.553 / 0.564 / 0.592

Zero-shot weight merging is worse than predicting the mean (NMSE > 1 in 2/3 seeds) and worse than retrieval and scratch training. Even with support-fit coefficients, the merged network loses to single-donor retrieval in all 3 seeds. Nonlinear families: ws_fit (n=32) 0.43–1.02 vs fs_fit 0.008–0.15, so function space wins in every seed and base. Function-space composition of the same donors is near-exact (zero-shot 0.004–0.015 on all families).

Diagnostics: median relative trunk drift ‖Δtrunk‖/‖trunk0‖ = 0.54 (`pre`), 1.31 (`rand`), 0.34 (`pre_lowlr`). Donor probe NMSE 0.004 (`pre`), 0.007 (`rand`), 0.077 (`pre_lowlr`). Lower drift gives a smaller ratio but does not make the merge usable: at drift 0.34 the donors are already noticeably under-fit, and the merge is still at NMSE ~0.8–1.0.

## Interpretation
In this setting, the donors' computation does not live in a linear subspace of weight space. Fine-tuning moves the hidden layers far (drift 0.3–1.3), so θ0 + Σ c_k τ_k is not close to Σ c_k f_k. Function-space composition of the same donors is about 100–275x better. For H1, combining donors in weight space by naive task arithmetic is not viable here. Synthesis must either compose in function space (exp 09 style) or keep the fine-tuning in a near-linear (very low-drift / large-width / NTK) regime. That regime was not reached here without making the donors themselves worse.

## Caveats / claim boundary
- Small MLPs (width 64), a single synthetic 8-D domain, an aggressive full fine-tune (1500 steps). Task arithmetic is known to work better with large pretrained models whose fine-tunes stay near-linear. This result does not refute that; it shows the method fails in an ORIGIN-scale donor bank.
- No permutation alignment was needed (shared base), so the failure is not a symmetry artifact.
- No wider networks, LoRA/linearized fine-tuning or TIES/DARE-style merges were tried. These are natural follow-ups (`pre_lowlr` was the only drift probe).
- The scratch baseline is shared across bases (it does not depend on the base).
- Not strict H1: the donors share lineage by construction.

## Deviations
- A smoke test (1 task per family, seed 1, not a registered seed) ran before the main run. After it, the exploratory `pre_lowlr` condition was added and declared in the PROTOCOL addendum. There was also a cosmetic fix (detach before float() in the L-BFGS loss). The gate, the registered conditions and the seeds were not changed.
