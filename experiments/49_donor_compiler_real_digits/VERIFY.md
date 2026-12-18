# VERIFY: exp 49 (adversarial check, 18 Dec 2026)

Verdict: **CONFIRMED with caveats.** The primary gate result is FAIL as reported. The exploratory logit numbers are also accurate, and they are correctly labelled post-hoc.

## Checks
1. **Pre-registration.** PROTOCOL.md mtime is 12:32:20, and results.csv is 12:52:27. The gate text in PROTOCOL.md matches the reported gate word for word.
   Note: run.py mtime is 12:54:45, *after* results.csv. The `RESPONSE` switch was added post-hoc, and README discloses this. The rerun below shows that the probability path still reproduces results.csv bit-exactly, so the edit did not change the primary run.
2. **Recomputation from raw CSVs.** I wrote an independent script that reads results.csv and results_logit.csv directly and does not use summary.json. All 120 gate medians, the win counts, the per-cell trained_compiler medians, the NMSE>10 counts (19-32 per cell) and the RBF n=64 range (0.358-0.401) match README and the claim. It gives Gate FAIL for prob and PASS for logit, which matches summary*.json.
3. **Rerun.** I reran seed 1 through run.run_seed (prob and logit, CPU, 1 thread). All 720 prob rows and all 384 logit rows match the saved CSVs with max relative difference 0.0. Medians: prob 0.670/53.9, logit 0.180/0.107.
4. **Leakage.** Donors train on the SOURCE half only, and the scalar standardization uses SOURCE statistics. Support and query are disjoint subsets of the TARGET half (query = target minus support). The compiler and pixel baselines see only support labels. Target-pool donor diagnostics are computed but never used for selection. The `exact` compiler uses true labels, but it is privileged and ungated. I found no leakage.
5. **Seed as unit.** The gate is per (seed, n) median, so the seed is the unit. 5 seeds.

## Caveats / disputes (minor)
- In key_numbers, "exact compiler max 0.14" is the max of the per-cell *medians*. Individual exact episodes reach 1.19 (s2) and 0.86 (s1).
- The "unrelated" bank has median digit AUC 0.36-0.47 on some seeds. That is *below* chance, so it carries anti-correlated signal and is not purely at chance. This does not change any conclusion.
- **Baseline asymmetry.** The compiler's donors were trained on about 900 labelled source images covering the same 10-digit label space. Pixel baselines get only 32/64 labels. The exploratory win therefore mostly shows that source-trained classifiers help. It does not show the value of the 1-3 donor compiler itself. One baseline is missing: ridge/logistic on all 12 trained donor outputs, or on the bank's hidden features. Without it, the claim that the compiler's *selection* adds value is untested. Pixel_logistic (C=1) and support_mlp are untuned, as README admits.
- The logit result is a single post-hoc variant and needs fresh pre-registration, as README already says. The claim boundary in README is appropriate.
