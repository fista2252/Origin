# Paired-group median source-CSV reproduction

Date: 2026-12-18  
Branch: `research/pair-median-csv-repro-2026-12-18`  
Base: `research/codex-handoff-45-46` at `561fe82cd27ce3e1064b962bdf90e3738f923d7c`

## Scope and classification

This is a focused arithmetic reproduction of the corrected 12-group paired comparison. It is **not** a new model experiment and provides no H1/H2 evidence. The compiler's target-label support is used in the underlying experiment; it is not strict weight-only synthesis.

## Frozen inputs and provenance

- Source CSV: `experiments/09_donor_compiler/results.csv` on `main`.
- Expected Git blob SHA: `fe6b45bf3b56f819ba167a3fce6d0dc04f94157d`.
- Source CSV size: 146,544 bytes; 1,408 data rows.
- The file was fetched from the public repository during this run. Its blob SHA is the same source identifier recorded by the canonical correction's `results.json`.
- Corrected verifier logic: two task seeds (40109, 40111) per group and method; average within group, then compare the 12 paired group means. Median is the conventional median of those 12 group deltas.

## Independently recomputed measurements

The CSV was parsed and the arithmetic recomputed in the bounded JavaScript execution environment (not by running the committed Python verifier).

| Support | Groups | Compiler mean NMSE | Opus Bayes mean NMSE | Mean paired delta | Median paired delta | Compiler lower |
|---|---:|---:|---:|---:|---:|---:|
| 32 | 12 | 0.0075123554383543616 | 0.007399532286856998 | +0.00011282315149736192 | -0.00010363487821026971 | 7/12 |
| 64 | 12 | 0.005949396267461035 | 0.006173708097175114 | -0.00022431182971407838 | -0.00024553263340871406 | 11/12 |

All 48 support/group/method cells had exactly the expected two seeds. These values exactly match the canonical `results.json` on `research/pair-audit-median-correction`.

## Limitations / uncompleted work

- The exact Python verifier has been added here but was **not executed** in this runtime.
- The 50,000-resample group bootstrap was **not rerun**. The canonical handoff explicitly says prior bootstrap intervals are not re-certified by the median correction. This remains open; no interval is endorsed by this report.
- This arithmetic reproduction does not establish independence of the 12 target groups, robustness across donor banks, or generalization to new tasks.
- No training, scoring of new models, paid compute, private data, or external spending occurred.

## Decision

The corrected medians and group-level arithmetic are supported by an independent parse of the exact public CSV. The 32-support mean still favors Opus Bayes despite 7/12 group wins for the compiler; the 64-support mean favors the compiler with 11/12 group wins. Do not summarize this as a uniform compiler win. Keep the 50,000-resample hierarchical bootstrap and independent donor-bank replication as separate pending work. H1 remains unsupported.
