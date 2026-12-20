# SFS-019 — Blind primitive transfer

**Question:** Can a source-derived basis reconstruct independently sampled target functions when no primitive parameters, phases, coefficients, or target examples are shared with the source library?

**Protocol:** 32 seeds; 180 independently sampled source functions per seed; target frequency shifts 0, 1.5, and 3; 36 noisy target observations. Compare PCA source-basis reconstruction with RBF kernel ridge and degree-5 polynomial ridge.

**Outputs:** `origin_results/sfs019.csv`, `origin_results/sfs019_summary.json`.

**Limit:** Synthetic function transfer only. The generator grammar is shared; this is not automatic primitive discovery, a universal substrate, or neural-weight generation.
