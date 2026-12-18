# Correction: pair-audit group medians

Date: 2026-12-16. This is a narrow correction to `research/donor-pair-clustered-audit`; it does not change Experiment 09 or its frozen protocol.

## Finding

The earlier audit's mean deltas, group-win counts, and reported bootstrap intervals are retained as previously reported, but its two `median_group_delta` values in `results.json` and `PROTOCOL.md` do not equal the median of the 12 group-level deltas listed by the frozen algorithm.

The source CSV is unchanged (main blob SHA `fe6b45bf3b56f819ba167a3fce6d0dc04f94157d`). I independently parsed all 1,408 rows and checked the 12 groups × two task seeds × two methods in each support condition.

| Pair support | Previous reported median | Correct median of 12 group deltas |
|---|---:|---:|
| 32 labels | -0.0000361152 | **-0.0001036349** |
| 64 labels | -0.0002096294 | **-0.0002455326** |

The previous values correspond to individual group deltas, not the median of the 12 values. For an even sample of 12, the median is the mean of the 6th and 7th sorted values. The committed verifier uses Python's `statistics.median`, which implements that definition.

## Recomputed point estimates

| Support | Compiler mean NMSE | Opus Bayes mean NMSE | Mean paired delta | Compiler-lower groups |
|---|---:|---:|---:|---:|
| 32 | 0.0075123554 | 0.0073995323 | +0.0001128232 | 7/12 |
| 64 | 0.0059493963 | 0.0061737081 | -0.0002243118 | 11/12 |

## Decision and limitations

The substantive interpretation is unchanged: no clear advantage at 32 labels; a small conditional within-bank advantage at 64 labels. Both support conditions reuse one donor bank. This is few-shot donor composition/head fitting, not strict zero-update weight synthesis, pruning, or distillation.

This correction does **not** re-run or independently certify the 50,000-draw bootstrap confidence intervals. The earlier bootstrap implementation and intervals remain separate evidence pending execution of the committed Python reference script in a suitable runtime. No training, model scoring, or external data download was performed.

## Reproduction

```sh
python audits/pair_audit_median_correction/verify_pair_audit_medians.py experiments/09_donor_compiler/results.csv
```
