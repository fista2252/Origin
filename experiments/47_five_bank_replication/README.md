# 47 · Five-bank replication of the exp 09 donor compiler

**Status: PASS** against the frozen gate in `PROTOCOL.md`, which was committed in `ba06ac0` before any bank was trained.
**Track:** support-labelled composition/adaptation. This is not strict H1.

## What ran

```
python experiments/47_five_bank_replication/run.py      # trains and scores banks 0..4
python experiments/47_five_bank_replication/analyze.py  # applies the frozen gate -> analysis.json
```

- **Environment:** Windows 10, Python 3.13.15, torch 2.14.1+cu126, NumPy 2.5.3. Donors were trained on a GTX 1660 Ti; everything was scored on CPU.
- **Code:** exp 09 is reused unchanged. Only the seeds come from `audits/five_bank_hierarchical_rng/seed_plan.py`, plus paired initialisation of the relevant and unrelated arms.
- **Scale:** 5 banks × 32 target groups × 2 draws × 2 support sizes.
- **Records:** each `bankN/` holds its `results.csv`, `summary.json`, `export_manifest.json`, the exported standalone models, and `manifest.json`. The manifest has SHA-256 hashes of the truth arrays, source inputs, initial weights, minibatch schedule and task arrays.
- **Not committed:** `bank.pt` (about 20 MB each). It can be regenerated exactly from the seeds.

## Result

The table shows median paired NMSE difference (baseline − trained compiler) for the main families (pair + triple, 48 episodes per bank). A positive value means the compiler is better.

| Baseline | Banks won, n=32 | Banks won, n=64 | Range of bank medians, n=64 |
|---|---|---|---|
| random_compiler (gate) | **5/5** | **5/5** | +0.925 … +0.955 |
| unrelated_compiler (gate) | **5/5** | **5/5** | +0.927 … +0.958 |
| support_mlp | 5/5 | 5/5 | +0.717 … +0.767 |
| single_donor_retrieval | 5/5 | 5/5 | +0.746 … +0.793 |
| raw_rbf | 5/5 | 5/5 | +0.564 … +0.602 |
| donor_rbf | 5/5 | 5/5 | +0.163 … +0.189 |
| donor_cubic_kernel | 5/5 | 5/5 | +0.188 … +0.217 |
| opus_pursuit | 5/5 | 5/5 | +0.057 … +0.077 |
| opus_bayes | 5/5 | 5/5 | +0.039 … +0.055 |

Per bank, the trained compiler:
- reaches a median query NMSE of 0.0058–0.0087;
- solves 48/48 main episodes (NMSE < 0.05) at both support sizes, in every bank;
- recovers the exact donor group in 44–48 of 48 episodes.

The link stress family is harder: median NMSE 0.049–0.122.

The primary gate needs 5 of 5 banks for each comparison. Under the one-sided exact sign test that is p = 1/32 ≈ 0.031 per comparison. **It passes.**

## Claim boundary

The exp 09 effect is not a property of one lucky donor bank: it replicates across five independently drawn synthetic banks within the same task distribution. This does **not** show:
- transfer to real models or real data (see experiments 49–51);
- robustness to distractor-heavy banks (see experiment 50);
- zero-shot weight synthesis (strict H1; see experiments 48 and 52).

The donors fit their source functions almost perfectly (probe NMSE about 0.003), which is far better than real model zoos will be.
