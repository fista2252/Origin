# Bootstrap scripts, actually executed (18 Dec 2026)

Settles open issue "bootstrap intervals unverified" in `docs/EXPERIMENT_REGISTRY.md`.

**Run:** Windows 10, Python 3.13.15, NumPy 2.5.3, main `e6e324b`. Input `experiments/09_donor_compiler/results.csv`, SHA-256 `6e76af1390ec270bbea72425eac9eca09eb866c17e92b9aba64b7de8c0772d14`.

```
python -I audits/pair_bootstrap_independent_rerun/bootstrap_audit.py experiments/09_donor_compiler/results.csv
python -I audits/donor_pair_clustered_audit/clustered_audit.py experiments/09_donor_compiler/results.csv
```

The raw outputs are saved next to this file.

| Pair family | Median group delta (compiler − baseline) | 95% percentile interval |
|---|---|---|
| 32 labels | −0.000104 | [−0.000710, +0.001277] |
| 64 labels | −0.000246 | [−0.000347, −0.000097] |

## Findings

1. The two scripts give **identical** numbers to each other.
2. **Neither committed `results.json` matches its own script's output.**
   - `donor_pair_clustered_audit/results.json` has wrong medians: −0.0000361 and −0.000210.
   - `pair_bootstrap_independent_rerun/results.json` has wrong interval ends: +0.001069 and −0.000118.

   Neither file was produced by running its script as committed. Both files are kept unchanged as historical records; use the executed outputs here.
3. **The conclusion is unchanged.** At 32 labels the interval includes zero, so there is no clear advantage. At 64 labels the interval excludes zero, so there is a small advantage. This is still one donor bank. Experiment 47 is the independent-bank replication.
