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
