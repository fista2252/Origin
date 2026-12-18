# Experiment 48 — Strict H1 on a locally trained digits model zoo

**Primary gate: PASS (5/5 seeds). H1 diversity contrast: PARTIAL (4/5 seeds).** Restricted to a toy setting. See the claim boundary.

## Question
Can a synthesizer that sees only zoo weights and 10-dim task descriptors ("digit set S vs rest") produce weights for a
held-out digits task (no target labels or data, no target updates) that beat nearest-descriptor retrieval and aligned
interpolation? Does a task-diverse zoo beat a replicate-heavy zoo with the same number of networks? The full
pre-registration is in PROTOCOL.md, written before any code ran.

Relation to the registry: exp 13 and exp 27 are the nearest rows. This experiment is new in three ways. It uses a
descriptor-conditioned zoo on real (bundled) digits data. Synthesis goes through a hypernetwork over permutation-aligned
weights. Its H1 contrast compares distinct tasks against init replicates at a matched number of networks.

## What ran
- `run.py <seed>` for seeds 0–4, one process per seed, run in sequence (log.txt). Each took 8–21 min wall time on the
  shared 4-core PC, CPU only, 1 thread. `analyze.py` aggregates the runs into results.csv, per_seed_summary.csv,
  gate.json and analysis_output.txt.
- Python 3.13.15, torch 2.14.1+cu126 (CPU), numpy 2.5.5, scipy 1.18.1, scikit-learn 1.10.0. Data: sklearn `load_digits`.
- Per seed, the run has three groups of networks. The zoo has 120 distinct tasks (|S| from 2 to 5). There are 48 extra
  replicate networks for HOM. There are 20 held-out targets (5 per size), and their complements are excluded from the
  zoo. The MLP is 64-32-1 ReLU (2,113 params). Zoo members reach a mean test AUC of 0.997–0.998 on their own tasks.

## Results: mean test AUC over 20 held-out targets, primary regime (independent inits), 120-network zoo

| Method | s0 | s1 | s2 | s3 | s4 | mean | mean acc |
|---|---|---|---|---|---|---|---|
| **SYN (hypernet, primary)** | **0.9825** | **0.9752** | **0.9676** | **0.9685** | **0.9768** | **0.9741** | 0.8924 |
| RIDGE (secondary synth) | 0.9736 | 0.9674 | 0.9721 | 0.9631 | 0.9693 | 0.9691 | 0.9100 |
| INTERP (aligned k=3) | 0.9764 | 0.9669 | 0.9554 | 0.9521 | 0.9635 | 0.9629 | 0.8906 |
| RET (nearest descriptor) | 0.9133 | 0.8779 | 0.8878 | 0.8916 | 0.9096 | 0.8960 | 0.8762 |
| MEAN aligned weights | 0.4441 | 0.4818 | 0.5084 | 0.4273 | 0.5388 | 0.4801 | 0.5235 |
| RAND init | 0.5136 | 0.4737 | 0.4613 | 0.5071 | 0.5396 | 0.4990 | 0.5044 |
| TRAINED on target (upper ref) | 0.9975 | 0.9979 | 0.9974 | 0.9983 | 0.9975 | 0.9977 | 0.9846 |

SYN minus INTERP per seed: +0.0061, +0.0083, +0.0122, +0.0164, +0.0133. SYN minus RET: +0.069 to +0.098.
**Primary gate (SYN > RET and SYN > INTERP in all 5 seeds): PASS.**

### H1 diversity contrast (SYN, N=60 networks)
| Zoo | s0 | s1 | s2 | s3 | s4 | mean |
|---|---|---|---|---|---|---|
| HET (60 distinct tasks) | 0.9765 | 0.9686 | 0.9499 | 0.9671 | 0.9577 | 0.9640 |
| HOM (12 tasks x 5 inits) | 0.9544 | 0.9292 | 0.9630 | 0.9345 | 0.9121 | 0.9386 |

**H1 contrast gate: PARTIAL (4/5; seed 2 reversed).** The other methods are reported but not gated. HET beat HOM in
5/5 seeds for RET (0.866 vs 0.808) and for INTERP (0.946 vs 0.832). RIDGE averaged 0.967 vs 0.941.

### Secondary regime: shared init (not gated)
On main120: SYN 0.9710, RIDGE 0.9690, INTERP 0.9624, RET 0.8959, TRAINED 0.9978. SYN beat INTERP in 4/5 seeds and
RET in 5/5. HET beat HOM for SYN in 5/5 (0.957 vs 0.931). The init-lineage regime barely changes the picture after
alignment.

## Caveats (read before citing)
1. **The win over interpolation is small and not uniform across targets.** SYN beats INTERP on only 9, 11, 8, 13 and 15
   of the 20 targets in seeds 0–4, which is 56/100 in total. The win in the seed means comes from SYN avoiding the
   occasional bad interpolation. It is not a consistent per-task improvement. SYN beats RET on 97/100 targets.
2. **Accuracy disagrees with AUC.** At logit threshold 0, SYN accuracy (0.892) is about equal to INTERP (0.891) and below
   the simple RIDGE map (0.910). SYN's rankings are good, but its bias/calibration is poor. The gate was pre-registered
   on AUC.
3. **RIDGE comes close.** A closed-form linear descriptor-to-weights map reaches 0.969. Most of the synthesis gain
   comes from the descriptor being compositional (set membership is close to additive in aligned weight space). A deep
   hypernetwork adds little on top of it.
4. **The H1 contrast is confounded by coverage.** HOM sees 12 distinct descriptors, HET sees 60. "Diverse > replicate"
   at a matched number of networks is the expected result. It differs from the "homogeneous" definitions used in
   exp 13 and exp 27, and it does not overturn those negatives. It is still the first local test where heterogeneous
   beat homogeneous with SYN in most seeds (4/5).
5. The targets are not semantically novel. Each target digit set is a new combination of digits that the zoo saw in
   other tasks. Exp 38's ambiguity theorem is not addressed. TRAINED (0.998) remains far above every zero-shot method.
6. Digits only, one architecture, 5 seeds, 20 targets per seed. The hyperparameters were set once in advance and never
   tuned.

## Deviations
- `analyze.py` was rewritten from pandas to csv/numpy because pandas is not installed in the venv. Analysis only; no
  score changed.
- run.py was edited before launch so it always writes `results_<seed>.csv`, with `analyze.py` merging them. Seeds ran
  as separate processes to stay near the 20-min per-run limit. Seed 0 took about 21 min because of CPU contention.
- None of the protocol design, the gate or the hyperparameters changed.

## Claim boundary
Supported: on sklearn digits set-membership tasks, a descriptor-conditioned hypernetwork over permutation-aligned zoo
weights, with zero target information, beats nearest retrieval in every seed (+0.08 AUC). It beats k=3 aligned
interpolation in every seed's mean (+0.006 to +0.016 AUC). It does not beat interpolation on most individual targets,
and a linear ridge map gets close. Not supported: generalisation to non-compositional or unseen semantics, other
architectures or data, or a strong H1 diversity claim.
