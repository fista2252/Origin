# ORIGIN Experiment 57 — Ceiling vs redundancy, and donor diversity

Exp 56 found the dense combiner flat from 32 to 64 CIFAR-10 donors (error did not shrink at all).
Two explanations, tested on Exp 56's own target tasks and donors:

1. **Ceiling / labels.** Support sizes n = 32, 128, 512, 2048. If same64 beats same16 at large n,
   the donors hold more information than few labels can use. If all stay equal, the donors are redundant.
2. **Diversity.** Libraries of equal size that swap CIFAR-10 donors for donors trained on CIFAR-100
   (16 coarse one-vs-rest) or SVHN (digits). Same architecture, so only the training data differs.

Libraries (nested): same16, same32, same64, c100_16, svhn_16, same16+c100_16, same16+svhn_16,
mix32 (same16 + 8 c100 + 8 svhn), mix64 (same32 + c100_16 + svhn_16).
Methods: dense_logit and feat_probe per library, plus scratch per n.
Seeds 0–3 (0–2 match Exp 56's held classes and donors). 11 target tasks, 2 draws: 6,688 rows.

Key contrasts: same32 vs mix32 and same64 vs mix64 (diversity at equal count);
same16 vs same64 at n = 2048 (ceiling).

Limitations: one target dataset (CIFAR-10), one small CNN architecture, donors normalised with CIFAR-10 statistics.

## Results (Kaggle 2× T4, 4 seeds, 6,688 rows, 2026-12-21)

Mean AUC; rerun with `python analyze.py results.csv`.

Unseen classes (family B), dense_logit:

| n labels | same16 | same32 | same64 | mix32 | mix64 | c100_16 | svhn_16 | scratch |
|---|---|---|---|---|---|---|---|---|
| 32 | .899 | .913 | .918 | .908 | .922 | .867 | .748 | .833 |
| 128 | .937 | .940 | .942 | .942 | .945 | .902 | .793 | .904 |
| 512 | .949 | .955 | .960 | .955 | .961 | .916 | .818 | .940 |
| 2048 | .954 | .962 | .967 | .961 | .968 | .922 | .828 | .969 |

feat_probe at 2048 labels (unseen): same16 .974, same64 .978, scratch .969.

Findings:

1. **Ceiling vs redundancy.** same64 − same16 stays positive in every seed at 2048 labels (unseen +0.013, error −28%; known +0.004). The extra donors carry information; Exp 56's flat curve at 32 labels was a label bottleneck, not exhausted data.
2. **Diversity at equal count does not help.** mix32 never beats same32 (known classes −0.013 at n=32; unseen ≈ tie). On unseen classes, adding 32 off-domain donors to 32 CIFAR-10 donors (mix64) gains about as much as adding 32 more CIFAR-10 donors. Donor value tracks relevance: CIFAR-100 donors are useful, SVHN donors alone are below scratch.
3. **Library edge shrinks with labels.** At 2048 labels scratch catches dense_logit on unseen classes; feat_probe keeps ~29% lower error.

Verdict: PART. Library size keeps helping when labels allow; heterogeneity alone does not. Relevance (routing/curation) is the lever. Caveat: all donors share one small CNN architecture.
