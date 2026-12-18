# Independent row-accounting audit: 103k donor compiler

**Date:** 16 December 2026  
**Scope:** Main commit `6a5cb7d60c7142c099a1cedc4b66fbe724558ca9`; experiment artifacts under `experiments/09_donor_compiler/`.  
**Method:** Independently parse the committed `results.csv`, recalculate trial counts, group/seed coverage, NMSE threshold counts and medians, then compare medians with `summary.json`. No model code was executed, no weights were loaded, and no new training or scoring occurred.

## Exact checks

CSV blob SHA-1 reported by GitHub: `fe6b45bf3b56f819ba167a3fce6d0dc04f94157d`.

- Total rows: **1,408**.
- Methods: **11**, each with **128** rows.
- For each family/support condition, the trained compiler has the following raw-row counts:

| Condition | Trials | Distinct target groups | Task seeds | NMSE < 0.05 |
|---|---:|---:|---:|---:|
| Pair, 32 labels | 24 | 12 | 2 | 24/24 |
| Pair, 64 labels | 24 | 12 | 2 | 24/24 |
| Triple, 32 labels | 24 | 12 | 2 | 24/24 |
| Triple, 64 labels | 24 | 12 | 2 | 24/24 |
| Saturating link, 32 labels | 16 | 8 | 2 | 2/16 |
| Saturating link, 64 labels | 16 | 8 | 2 | 3/16 |

Recomputed trained-compiler medians (all matched `summary.json` within 1e-12):

| Condition | Recomputed median NMSE |
|---|---:|
| Pair, 32 | 0.006750369682900628 |
| Pair, 64 | 0.005464652096700065 |
| Triple, 32 | 0.007744885332448827 |
| Triple, 64 | 0.006869907675170823 |
| Link, 32 | 0.08163363593795539 |
| Link, 64 | 0.07129379092585894 |

The arithmetic independently confirms the published **96/96 pair+triple threshold passes** when the two support budgets are counted as separate scored conditions, and the **5/32 link passes** across both support budgets.

## Interpretation and dependence limits

These are not 96 independent target tasks. The 96 figure is 24 pair draws + 24 triple draws at each of two nested support budgets. Within a family and support condition, the 24 rows comprise 12 target-group identities evaluated at two task seeds. The same source bank is shared across all rows, and the 64-label condition uses the first 64 support points while the 32-label condition uses the first 32. Thus the support-budget results are paired/nested, not independent replications. The eight link groups are also reused across the two support budgets.

This audit verifies arithmetic consistency, not correctness of the simulator, source training, model selection, baseline tuning, hidden data isolation, TorchScript execution, or the scientific validity of the synthetic task distribution. The frozen protocol and replay script remain the authority for those checks. The published `replay.py` was inspected but **not executed** here because this run had GitHub file access only and no repository checkout / Python runtime with the binary TorchScript and NPZ assets.

## Research classification

The 103k study is **few-shot donor composition and target-specific head fitting**: the compiler receives 32 or 64 target labels and fits interaction coefficients. It is not strict H1 zero-anchor weight-only synthesis, not pruning, and not distillation. Its positive result is bounded to held-out compositions of one synthetic source-function bank. The link stress result is a clear failed gate for the tested multilinear head and must remain visible.

## Reproducibility helper

Run `python audits/donor_compiler_row_audit.py` from the repository root. The script uses only Python's standard library and committed CSV/JSON files; it performs no training or model execution.
