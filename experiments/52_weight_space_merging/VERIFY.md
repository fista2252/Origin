# VERIFY — Exp 52 (adversarial check, 2026-12-18)

Verdict: **CONFIRMED_WITH_CAVEATS**. Gate status FAIL stands.

## 1. Pre-registration
- File mtimes: run.py 12:34:59, PROTOCOL.md 12:35:00, results.csv/summary.json/run_log.txt 12:43:21, README 12:43:45. The run took 489 s, so it started at about 12:35:12, after the last PROTOCOL edit. This is consistent with the protocol being written first. The folder is untracked in git, so there is no commit history to prove the order further.
- The gate text in the claim matches PROTOCOL.md word for word. The run.py gate logic (`ws <= 2*fs` per seed on `pre`; PARTIAL if any `pre` seed passes or if all `rand` seeds pass) implements it.
- The smoke test (seed 1) and the `pre_lowlr` addendum are disclosed. The smoke-test outputs were not saved, so they cannot be checked.

## 2. Recompute from raw CSV (2880 rows, independent script)
Every headline number reproduces from results.csv:
- Primary `pre` ws_zs / fs_zs: 1.240/0.0045 (275.4x), 1.216/0.0049 (247.1x), 0.816/0.0046 (175.8x). 0/3 pass.
- `rand` ratios: 134.1 / 207.7 / 157.8. `pre_lowlr` ratios: 11.3 / 9.8 / 9.2.
- Linear, n=32, `pre`:
  - ws_fit 0.471/0.607/0.503
  - fs_fit 0.0051/0.0059/0.0053
  - retr 0.381/0.438/0.473
  - scratch 0.553/0.564/0.592
- Drift medians 0.535–0.546 (`pre`), 1.31–1.33 (`rand`), 0.33–0.35 (`pre_lowlr`). Probe NMSE 0.004 / 0.007 / 0.075–0.079.

## 3. Rerun
A copy of run.py was run in a scratch directory (only the output path changed) with seeds 101 and 303 on CPU with 1 thread. It took 340 s. All 1920 rows are bit-identical to the original CSV (max relative difference 0.0).

## 4. Leakage
None found:
- ws_zs coefficients come from donor outputs on 4096 unlabeled probe inputs.
- fs_fit standardization and ridge use support rows only.
- retr uses LOO on the support set only.
- The ws_fit L-BFGS uses the support set only.
- Query labels are used only for scoring.

## 5. Issues / caveats found
1. **Minor misstatement:** "Nonlinear ... ws_fit 0.43–1.02 vs fs_fit 0.008–0.15 in every seed and base". The fs_fit range holds only for `pre`/`rand`. In `pre_lowlr`, fs_fit reaches 0.137–0.244. The direction (ws_fit worse) does hold in every seed and base.
2. **"ws_fit loses to retrieval" is a median-level statement.** Per task (`pre`, linear, n=32), ws_fit beats retr in 7/16, 7/16 and 10/16 tasks. In exploratory `pre_lowlr` seed 101, the ws_fit median (0.386) beats retr (0.450).
3. **Fairness of the weight-space baseline:**
   - ws_zs and ws_fit use one coefficient per donor, shared by all layers, with no global scaling λ and no per-layer coefficients.
   - The base readout is zeroed, so donors must learn the readout from scratch, which forces large trunk drift.
   - Standard task arithmetic tunes λ (often 0.3–1).
   - The claim already calls the method "naive", and its caveats list LoRA, linearized fine-tuning and TIES/DARE as untried. The result covers this specific naive variant only.
4. The scratch baseline is a single, untuned configuration. It is not used in the gate.
5. The seed is the unit: per-seed medians are taken over 16 linear tasks, with 3 independent seeds. Correct.

## 6. Claim boundary
The headline stays within its boundary: small synthetic MLPs, shared lineage, naive task arithmetic. It should not be read as "weight-space synthesis is impossible". It means naive full-fine-tune task arithmetic failed here.
