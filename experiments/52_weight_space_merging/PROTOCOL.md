# Exp 52 — Weight-space merging vs function-space composition (pre-registered)

Written before any score was generated. Registry check: no row in `docs/EXPERIMENT_REGISTRY.md` tests weight-space merging / task arithmetic of donors fine-tuned from a shared base. Closest rows: 09/11 (function-space composition with a fitted head — reused here only as baseline (c)), 13 (checkpoint transport, heterogeneous auxiliaries — different question), 26 (weight matching between independently trained nets — permutation alignment, not task arithmetic of shared-base deltas). This experiment is therefore new; it does not rerun any registry entry.

## Question
If donors are fine-tuned from ONE shared base, can their computation be combined in WEIGHT space (one merged network, θ = θ0 + Σ c_k τ_k) as well as in FUNCTION space (run donors separately and combine outputs)? Does this hold zero-shot (coefficients from the task spec, no target labels) and for nonlinear composites?

## Design
- Source functions: exp 09 `truths()` generator (8-D, uniform [-1,1]^8), 12 sources per seed; truth seed, unrelated-pretraining truth seed, input seeds and init seeds are all derived from the run seed (independent per seed). Sources are standardized with their source-training mean/std (z_k).
- Network: 8→64→64→1 GELU(tanh) MLP.
- Two base conditions (both get a ZERO readout layer so f_base ≡ 0 and task arithmetic is not biased by a base offset):
  - `pre`: trunk pretrained 3000 Adam steps (lr 2e-3, batch 256) on the standardized mean of 12 UNRELATED sources (independent truth seed); readout then zeroed.
  - `rand`: random init trunk, readout zeroed.
- Donors: from each base, fine-tune one network per source (12) for 1500 Adam steps, lr 1e-3, batch 256, on 16,384 source inputs. Task vector τ_k = θ_k − θ0. Recorded: donor probe NMSE, relative trunk drift.
- Targets (per seed, fresh coefficients, donor groups drawn by seeded RNG): 8 tasks in each family
  - `lin2`: Σ c_k z_k over 2 sources; `lin3`: over 3 sources; c ~ ±U(0.5,1.5)
  - `prod`: c1 z_i + c2 z_j + c3 z_i z_j  (c1,c2 ~ ±U(0.3,0.8), c3 ~ ±U(0.7,1.35))
  - `tanh`: tanh(g·Σ_{3 sources} c_k z_k) + 0.15·Σ c_k z_k, g ~ U(1,2.5), c ~ ±U(0.3,0.8)
  - Support 64 points (32 = first 32), query 1024 points. No label noise. NMSE = MSE / Var(query target).
- Methods (per base condition, donor set S given by the spec except (d),(e)):
  - (a) `ws_zs` zero-shot weight merge: θ = θ0 + Σ_{k∈S} c_k τ_k, plus additive readout bias b. (c,b) = least-squares projection of the spec formula evaluated on DONOR outputs onto span{1, donor outputs in S}, computed on 4096 unlabeled inputs (no target labels). For linear targets this recovers the spec coefficients.
  - (b) `ws_fit` support-fit weight merge: (c,b) fitted by L-BFGS on support MSE through the merged network; best of two inits (zeros; function-space linear LS solution); n = 32/64.
  - (c) `fs_zs` function-space zero-shot: spec formula applied to donor outputs. `fs_fit`: exp-09-style standardized ridge (λ = n·1e-3) on donor outputs in S plus all their products (pair/triple), fitted on support.
  - (d) `retr`: best single donor from all 12, chosen by analytic LOO of y ~ a + b·f_k on support.
  - (e) `scratch`: support-only MLP (same arch, random init), Adam lr 3e-3, wd 1e-4, 1000 full-batch steps.
- Seeds: 3 independent run seeds {101, 202, 303}. The seed is the unit; per-seed medians over the 16 linear tasks reported.

## Pre-registered gate
PRIMARY (H1-relevant): in the `pre` base condition, for every seed (3/3), median query NMSE of `ws_zs` over linear tasks (lin2+lin3) ≤ 2 × median NMSE of `fs_zs` over the same tasks.
- PASS: primary holds 3/3 seeds.
- PARTIAL: primary holds in 1–2 seeds, or holds 3/3 only in the `rand` condition.
- FAIL: otherwise.
Secondary (reported, not gating): (i) same comparison in `rand`; (ii) `ws_zs` vs `retr` and `scratch` at n=32 on linear tasks; (iii) nonlinear families: `ws_fit` vs `fs_fit` per seed (expectation: weight-space cannot express products, so loses); (iv) relationship of merge error to trunk drift.

## Claim boundary
Synthetic 8-D regression, small MLPs, shared base by construction. A pass shows weight-space task arithmetic of shared-base fine-tunes reproduces function-space linear composition here; it says nothing about heterogeneous/lineage-disjoint donors (strict H1) or real checkpoints.

## Addendum (written after a smoke test, before the registered seeds were run)
A 1-task-per-family smoke test on NON-registered seed 1 (pipeline check) showed `ws_zs` NMSE ≈ 0.4–1.3 vs `fs_zs` ≈ 0.003–0.006, with median relative trunk drift 0.58 (`pre`) and 1.35 (`rand`). The gate above is NOT changed. One EXPLORATORY base condition is added because of what the smoke test showed, and is labelled post-hoc: `pre_lowlr` = same pretrained base, donors fine-tuned with lr 1e-4 (10x smaller) for 1500 steps, to probe whether merging works in a low-drift (near-linear) regime. It does not enter the gate.
