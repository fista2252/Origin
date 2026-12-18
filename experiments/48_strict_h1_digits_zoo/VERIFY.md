# VERIFY — Exp 48 (adversarial verification, 2026-12-18)

Verdict: **CONFIRMED_WITH_CAVEATS**. Primary gate PASS (5/5) and H1 contrast PARTIAL (4/5) reproduce.

## Checks
1. **Pre-registration.** PROTOCOL.md mtime 12:32, run.py 12:34, first results_0.csv 12:55, analysis 13:43. The protocol predates every score. The gate text in PROTOCOL.md matches the gate in the claim word for word. The folder is untracked in git (`??`), so mtimes are the only evidence of order; no commit history exists.
2. **Recompute from raw CSVs.** I recomputed from results_{0..4}.csv. These have 3400 rows and match results.csv row for row. Every reported number matches to 4 dp: SYN/INTERP/RET/RIDGE per seed; means 0.9741/0.9629/0.8960/0.9691; TRAINED 0.9974-0.9983; per-target wins over INTERP 9/11/8/13/15 (56/100) and over RET 20/19/20/18/20; HET 0.9640 vs HOM 0.9386 at 4/5; shared regime 0.9710/0.9624/0.8959 at 4/5; accuracy 0.892/0.891/0.910/0.985. Gate counts: SYN>RET 5/5, SYN>INTERP 5/5 (margins +0.006 to +0.016).
3. **Rerun.** I copied run.py to a scratch directory and reran seed 4 with CPU and 1 thread, taking about 6 min. All 680 rows are **bit-identical** (max |dAUC| = 0). Seeds 0-3 were not rerun.
4. **Leakage.** None found. Target sets and their complements are removed from the zoo pool, which matters because flip augmentation would otherwise give the exact target. Synthesis uses only zoo weights and descriptors. Input standardisation uses train-split X only, with no labels. No early stopping or selection uses the target test split. Hyperparameters are fixed and match the protocol. Zoo networks are trained on the same train images, but with labels for other tasks, as the design intends.
5. **Baselines.** No method was tuned, including SYN. INTERP's k=3 is fixed and untuned, so a tuned k or distance-weighted interpolation might close the +0.006 to +0.016 gap. RET uses one unaligned network, which is correct because alignment does not change the function. The untuned closed-form RIDGE beats SYN in seed 2 of main120 and on the het60 and hom60 means (0.9669 vs 0.9640; 0.9406 vs 0.9386). The "deep hypernetwork" part of the claim is therefore not established. Only "a descriptor-conditioned map beats retrieval and k=3 interpolation" is supported.
6. **Seed as unit.** Yes. The gate uses per-seed means over 20 targets, and per-seed numbers are reported.
7. **Small deviation.** The protocol says "align to member 0, then 5 rounds to mean". The code runs 6 rounds, aligning to member 0 first and then to the running mean 5 times, which is equivalent. Not material.

## Caveats beyond README
- The per-target edge over INTERP is a coin-flip (56/100). Size-4 targets show almost no edge (+0.003, 11/25 wins).
- The HOM penalty mostly hurts INTERP and RET, whose nearest neighbours are replicates. SYN's HET>HOM result is the confounded coverage contrast already noted in the README.
- The claim boundary in README is appropriate: recombination of seen digits, toy setting, far below TRAINED (0.998).
