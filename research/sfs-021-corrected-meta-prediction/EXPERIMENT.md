# SFS-021 — Neural weight functional transfer

**Question:** Can weights of a held-out neural donor be reconstructed from a subspace fitted to other donors, and does the reconstructed network preserve the held-out function?

**Protocol:** 24 seeds; 8 synthetic regression tasks per seed; same MLP architecture (1 → 32 → 16 → 1) and shared initialization seed. Hold out one donor, fit PCA on the other seven weight vectors, and evaluate reconstructed weights on a dense grid. Compare PCA (1, 2, 3, 5 components), donor-mean weights, and donor-output ensemble.

**Outputs:** `origin_results/sfs021.csv`, `origin_results/sfs021_summary.json`.

**Limit:** Same-architecture synthetic pilot only. Function-space error is primary; this does not establish arbitrary or cross-architecture weight synthesis.
