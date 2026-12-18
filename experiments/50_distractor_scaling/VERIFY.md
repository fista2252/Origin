# VERIFY — exp 50 (adversarial check, 18 Dec 2026)

**Verdict: CONFIRMED with caveats. Status PASS stands.** Every central number recomputes from the CSVs. World 2 was retrained from scratch and rescored, and the result is bit-identical.

## Checks
1. **Pre-registration.** File mtimes: PROTOCOL.md 12:32:11, run.py 12:32:42, analyze.py 12:33:09. The first world0 artefact is source_fit.json at 12:36. The first results CSV is 12:41, and README is 12:59. The gate in PROTOCOL.md matches the gate in the claim and in analyze.py word for word (≥ 0.8× at 64 labels, K=36 vs K=0, per world, 3/3 for PASS). The folder is untracked in git, so mtimes are the only evidence. They are consistent with the protocol being frozen first.
2. **Recomputation from raw CSVs** (864 rows, 48 per cell, my own script). Every number matches the claim and summary.json:
   - Exact recovery at 64 labels, K0/K12/K36: w0 48/46/46, w1 48/48/47, w2 48/48/47.
   - Exact recovery at 32 labels: 43/41/39, 43/43/37, 44/42/35.
   - Pair-only exact at 32 labels: 19→15, 19→13, 20→11. Triples are 24/24 in all cells.
   - Distractor intrusions at K=36: 2, 1, 1 at 64 labels and 7, 6, 10 at 32 labels.
   - NMSE < 0.05: 48/48 in all 18 cells. The maximum NMSE over all 864 rows is 0.0459.
   - Median paired ΔNMSE is 0 in every cell. Mean Δ is at most 0.0013 (w1, n32, K36) and the maximum Δ is 0.035.
   - Wrong selections: 71/71 are the true group plus exactly one extra donor, all on pair targets. 35 of the extras are distractors and 36 are relevant donors.
   - Median fit time at 64 labels: 0.013 / 0.143 / 1.20 s.
3. **Rerun.** `run.train_members` and `run.episodes` were imported from a scratch script, and world 2 was retrained from its seeds (324 s CPU, one thread). Weights, mean and std differ from the cached `world2/bank48.pt` by exactly 0. Rescoring gives the same selection in 288 of 288 rows, a maximum |ΔNMSE| of 0, and exact counts identical to the CSV. Worlds 0 and 1 were not retrained, because of time. Their CSVs are internally consistent.
4. **Leakage.** `compiler.solve` receives only `z[:n], y[:n]` (support). Query rows are `x[64:]`, which do not overlap the 32- or 64-point support. Distractors are trained only on their own truth seeds. Normalisation mean and std come from the source-input distribution, not from targets. I found no leakage of target or query data into selection or synthesis.
5. **Baselines and fairness.** The reference is the same unchanged exp 09 compiler at K=0. That makes the comparison fair, but the reference sits at ceiling, at 48/48 for 64 labels. There is no alternative selector, for example a greedy one, so this run does not test whether the compiler is better than another method.
6. **Unit.** The world (n=3) is the unit, and the gate is applied per world. Per-world numbers are reported. The 48 episodes inside a world are not treated as independent for the gate.

## Issues
- **The gate is very lenient.** The primary gate passes at 39/48 or better against 48/48, and the observed minimum is 46. The secondary gate (NMSE < 0.05) is saturated in all 18 cells and cannot separate the conditions. One intruded episode reached 0.046, close to the threshold. The README states this caveat honestly.
- **The informative signal is ungated.** At 32 labels, exact pair recovery falls by 4, 6 and 9 out of 24. This is a real degradation, and it is reported descriptively only.
- **Triple robustness is partly an artifact of the arity cap of 3.** The README acknowledges this.
- **World 0 setup differs.** Its relevant donors were co-trained with 12 rather than 48 members, and its extra distractors use different init and schedule seeds. This is a minor heterogeneity and was disclosed.
- **Folder state.** The folder is untracked. The 19 MB banks in `world*/bank48.pt` should not be committed.

## Claim boundary
The claim is confined to exp 09's synthetic truth family, banks of at most 48 donors, independent same-family distractors, and the support-labelled track rather than strict H1. All of this is stated correctly.
