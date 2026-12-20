# SFS-020 — Held-out operator composition

**Question:** Does a basis learned from primitives, mixtures, and single-step compositions support reconstruction of multi-step ordered operator sequences absent from source?

**Protocol:** 32 seeds; target depths 2–5. Source contains primitives, random mixtures, and single-step uses of four operators. Targets use fixed multi-step sequences excluded from source. Compare PCA source-basis reconstruction with RBF kernel ridge and degree-5 polynomial ridge using the same 36 noisy target observations.

**Outputs:** `origin_results/sfs020.csv`, `origin_results/sfs020_summary.json`.

**Limit:** Synthetic compositional generalisation under a shared primitive set; not discovery of unknown primitives or neural-weight generation.
