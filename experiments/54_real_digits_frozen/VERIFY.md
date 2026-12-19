# VERIFY: exp 54 (adversarial verifier, 19 Dec 2026)

Verdict: **CONFIRMED_WITH_CAVEATS**. The gate result is PARTIAL (66/80), as claimed.

## Checks
- **Protocol before results (mtimes, +0500):** PROTOCOL.md 18:04:34, analyze.py 18:04:46, run.py 18:04:49,
  results.csv / donor_diagnostics.json 18:23:45, summary.json 18:23:48, README.md 18:24:54. The protocol and the gate
  code both predate every score. The folder is untracked in git, so mtimes are the only evidence, and they can be faked.
- **Gate text:** the claim's gate matches PROTOCOL.md (8 baselines, 5 seeds x 2 n, all 80 medians > 0 for PASS,
  PARTIAL rule on random and unrelated). analyze.py implements it as written: the median is taken per seed, so the
  seed is the unit. pixel_logistic runs on 24 episodes per seed, as the protocol says.
- **Independent recompute** from results.csv with my own csv/numpy script, not analyze.py:
  - 4,560 rows: 480 per method and 240 for pixel_logistic; 912 rows per seed for seeds 10-14; 480 episodes.
  - 66 of 80 medians > 0. All 60 non-dense medians are > 0. 14 of 20 dense medians are <= 0. The dense deltas range
    from -0.0222 to +0.0049, and the compiler wins 15-27 of 48 episodes.
  - Ranges of per-seed median NMSE (n=32 / n=64):
    - trained compiler: 0.147-0.218 / 0.095-0.159
    - pixel_rbf: 0.488-0.582 / 0.352-0.399
    - donor_ridge: 0.140-0.180 / 0.103-0.148
    - pixel_donor_ridge: 0.157-0.196 / 0.105-0.146

    All match the claim.
  - Per family, count of per-seed dense medians > 0 (out of 20): gated 20, set2 11, set3 2, weighted3 0.
    - Gated, compiler vs donor_ridge: 0.168 vs 0.320 (n=32) and 0.086 vs 0.204 (n=64).
    - set3 at n=32: 0.416 vs 0.150.

    All match the claim.
  - summary.json gate = PARTIAL. Donor diagnostics: the trained bank has median digit AUC 0.996-0.998 and scalar NMSE
    of about 0.0004. The random and unrelated banks are at chance (AUC 0.39-0.58). Wall time from run.log is 1,107 s
    (about 18.5 min).
- **Reproduction:** I reran seed 10 in full by importing run.run_seed, with output kept in the scratchpad and nothing
  written here. All 912 rows match the stored NMSE to within 2.2e-16 (bit-exact up to float rounding).
- **Leakage:** none found.
  - The donors are trained on the SOURCE half only, and scalar standardization uses SOURCE statistics.
  - Supports and queries come from TARGET, and the query is TARGET minus all 64 support points (the n=32 query also
    excludes the other 32 points).
  - Every RidgeCV fit, the compiler solve and the support_mlp fit see support labels only.
  - Target labels feed only the target construction.

## Caveats (added by the verifier or reinforced)
- **"set2 is a tie" is soft.** 11 of 20 dense medians are > 0, and the pooled medians favour dense ridge slightly
  (0.143 vs 0.142 and 0.139 at n=32; 0.114 vs 0.106 and 0.109 at n=64).
- **Dense ridge has no product features,** so its loss on gated is structural (the claim says so).
- **The 66/80 count hides the main finding.** The comparison the claim calls central (sparse selection vs dense) is
  lost on 3 of 4 families.
- **pixel_logistic and support_mlp are untuned,** and RidgeCV uses a fixed alpha grid from 1e-3 to 1e3.
- **The donors know the label space:** they were trained on about 900 labelled SOURCE digits in the same 10 classes,
  so donor methods have a large information advantage over the pixel baselines.
- **Claim boundary unchanged:** 8x8 sklearn digits, in-grammar targets only, and no statement about scale or strict H1.
