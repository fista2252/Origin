# Independent per-seed aggregation audit: weight-covariance pilot

**Question:** Does the committed four-seed `results.csv` independently reproduce the reported 32-unit means and frozen gate decision?

**Scope:** aggregation/reproducibility audit of an exploratory teacher-weight Gaussian covariance-prior study. Not a new model experiment, strict H1 test, or zero-update synthesis result. The method approximates a known teacher using analytic Gaussian ReLU feature algebra. Its 256-real-input comparator is privileged calibration/adaptation.

## Frozen rule
At width 32, for each of digits MLP, digits CNN, and cancer MLP, the full weight-derived prior must reduce mean held-out teacher-logit NMSE by at least 10% versus both isotropic and random prior, while retaining mean balanced accuracy within 0.01 absolute of isotropic. Four split seeds: 6201, 6207, 6213, 6219.

## Independent recomputation
| Configuration | Isotropic NMSE | Random-prior NMSE | Full-prior NMSE | Change vs isotropic | Change vs random | Gate |
|---|---:|---:|---:|---:|---:|---|
| Digits MLP | 0.0211081796931 | 0.0206647080162 | 0.0150411690710 | -28.7425% | -27.2133% | Pass |
| Digits CNN | 0.2700632008139 | 0.2864036520903 | 0.2466663847321 | -8.6635% | -13.8746% | Fail |
| Cancer MLP | 0.000696202439791 | 0.00108560128324 | 0.000724949107496 | +4.1291% | -33.2214% | Fail |

The full prior fails two of three configuration gates: it misses the 10% isotropic improvement for the CNN and is 4.13% worse than isotropic on cancer. Averaging configurations would conceal failures and violates the frozen rule. The privileged real-calibration comparator has mean NMSE 0.00233281009158 (digits MLP), 0.0281062093748 (digits CNN), and 0.000388564293257 (cancer), better than the full prior in all three; it uses 256 unlabeled training inputs and is not weight-only.

## Classification and decision
- This is teacher compression / pruning-style functional approximation with a weight-derived kernel prior, not heterogeneous weight-population synthesis.
- The 32-unit dense unrolled CNN has 2,378 scalars versus 1,024 in the compact original CNN; that configuration is not compression.
- The 216-row source table spans widths and methods; this audit uses the 72 width-32 rows (3 configurations × 6 methods × 4 seeds). Split seed remains the replication unit.
- Archive this covariance heuristic as gate-failed. Do not continue tuning without a genuinely different mechanism. Prioritize licensed, lineage-disjoint public model weights and strict H1 controls.

## Reproduction
From repository root:
```sh
python audits/covariance_pilot_seed_aggregation/audit.py experiments/weight_covariance_pilot/results.csv --out /tmp/covariance_audit.json
python -m unittest audits/covariance_pilot_seed_aggregation/test_audit.py -v
```

This uses the committed public per-seed CSV and does not require the companion ZIP. It cannot replay teacher training or validate the underlying four training runs. No new training or scoring was performed.