# Completeness critique of experiments 48-52 (18 Dec 2026)

Written by the swarm's critic agent. No new runs.

COMPLETENESS CRITIQUE, exps 48-52 (no new runs)

H1 (strict, zero target training): Exp 48 is the only strict-H1 result in the batch. It passed 5/5, but the claim it supports is narrow. A descriptor-conditioned map over aligned zoo weights beats retrieval by a lot (0.974 vs 0.896) and beats untuned k=3 interpolation by a little (+0.006 to +0.016, 56/100 targets). An untuned linear ridge map nearly matches it (0.969) and beats it in seed 2. The targets are new recombinations of seen digit sets in a nearly additive grammar. That is interpolation within the zoo's span, not new semantics (exp 38's information barrier still stands). The diversity contrast was PARTIAL and confounded by coverage, so it does not overturn the exp 13 and exp 27 negatives. Exp 52 closes one door: naive weight-space task arithmetic is 176-275x worse than function-space composition at this scale. Net: H1 is supported only as "zoo-span interpolation in an aligned linear-ish weight space", and that is weak.

Support-labelled donor reuse:
- Solid: the compiler beats donor-free baselines when targets lie in its grammar and donors have probe NMSE <= ~0.2 (exp 51). It survives 36 distractors at 64 labels (exp 50). It beats random and unrelated banks (exp 49, logit variant).
- Weak: exp 49's primary gate FAILED. The rescue was post-hoc (logit clip) and has no donor-feature linear-probe baseline. Exp 50's gate was saturated; the real effect (pair recovery at 32 labels: 19, 19, 20 -> 15, 13, 11 of 24) was ungated. Exp 51 builds targets as exact compositions of donor mechanisms, so the result is partly by construction. Weak baselines: untuned MLPs, and an identical init seed across seeds.

What the swarm missed:
1. The strongest baseline everywhere: a ridge/logistic over all donor outputs or hidden features, fit on the support labels. Without it, the value of sparse donor selection is unproven.
2. Mechanism mismatch: targets outside the compiler's grammar, or donors of related but different functions.
3. A tuned or distance-weighted interpolation in exp 48, and a calibration fix there.
4. A second real dataset. Every real-data result is on 8x8 digits.
5. Fresh pre-registered seeds for exp 49's logit variant.
6. Git-tracked pre-registration. All ordering evidence is file mtimes.

Single most informative next experiment: a frozen replication of exp 49's logit variant, extended into a falsification test.
- Datasets: digits and a second bundled dataset (wine, or breast_cancer feature subsets). New seeds 10-14.
- Target families: in-grammar, plus out-of-grammar (XOR-of-three, thresholded sums, relabelled classes).
- Baselines: an all-donor-output ridge/logistic probe (C tuned by support LOO), LOO-tuned RBF, and kNN.
- Gate (pre-registered): compiler median NMSE < the all-donor probe in >= 4/5 seeds, separately for in-grammar and out-of-grammar.
- Expected outcome: wins in-grammar, ties or loses out-of-grammar. That would bound the claim honestly.
- Compute: donor banks ~2-4 min per seed on CPU. Exhaustive selection over 12 donors is ~0.01 s per episode. About 5 seeds x 2 datasets x ~10 min = ~1.5-2 h on 1 thread, or ~30-40 min on 4 cores. The GPU is unnecessary, though the GTX 1660 Ti could train the banks in seconds.

Key files: C:/Users/PC/AppData/Local/Temp/origin_survey/repo/experiments/{48_strict_h1_digits_zoo,49_donor_compiler_real_digits,50_distractor_scaling,51_donor_quality_curve,52_weight_space_merging}/README.md
