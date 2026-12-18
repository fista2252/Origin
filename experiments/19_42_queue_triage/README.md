# ORIGIN research queue 19–42 — CPU triage

Review-only research, 15 December 2026. Based on the queue at trajectory-lab commit 1ec90d1dbb6fc6b890872e60dd2148711e700f80. **19 of 24 items received measured tests, several at reduced scope; five not run. No V1, H1/H2/H4/H6, novelty or lifecycle speed breakthrough.** Main is not to be modified. No paid compute. There are 2,508 recorded rows, including shared/repeated comparator scores and timed passes, not independent samples. All six CSVs are included. Results are exploratory, not external replication.

## Decision ledger

| ID | Queue item | Status / finding |
|---|---|---|
| 19 | Statistics vs checkpoints | Negative cost gate. Exact full coordinate probes recover the new subset head, but median numeric archive payload 39,984 B vs 10,584 B packed G/B, and 1.497 vs .197 ms. Stop active capture where statistics can be stored directly. |
| 20 | Optimal probe budget | Failed. Smallest tested factor+cross-moment payload 19.2% (diabetes), 22.2% (cancer), 40% (digits) of dense packed statistics, already above 10% budget. No successful 10x compression; pivoted selector had privileged Gram access. |
| 21 | Stochastic objective recovery | Conditional numerical gate passed, cost failure. At 256 rows and 64 repetitions per direction, same-batch paired secant medians .002389/.000681/.001775 (digits/cancer/diabetes), direct covariance at equal sampled row evaluations .00001025/.000000666/.000009598. Deliberately favorable paired probes, not ordinary SGD. |
| 22 | Quantization and metadata | Partial. Known LR fp16 medians <=2.98e-5, maximum <=4.20e-5; int8 medians .01575 to .09560 fail 1% threshold. Unknown LR nonidentifiable in general; wrong-scale approximate predictions not proof of metadata recovery. Momentum and missing checkpoint gaps untested. |
| 23 | Independent learned representation transfer | Reduced digit MLP pilot failed. Learned ridge vs random at 5/20 shots per class: 81.29/87.24% vs 73.61/80.67%; raw RBF 88.85/96.53%. No CNN/CKA suite. |
| 24 | Capability transplant | Reduced source-disjoint digits 0–4 to 5–9 pilot failed. At 20 shots, fine-tune 94.55%, scratch 95.42%, raw RBF 96.53%, learned probe 87.24%. No full LoRA, stitching or distillation comparison. |
| 25 | Cross-architecture translation | Partial exact width-expansion check. Function-preserving splitting and zero-padding match trained width-24 model (99.51%); random expansion also 99.51%; independently trained width-40 99.38%. Same source tasks; no H4 or new capability. |
| 26 | Symmetry-aware weights | Partial. Canonicalization exact software test; independent same-task interpolation unaligned 88.07%, canonical sort 92.87%, weight matching 99.02%, activation-correlation Hungarian 98.15%, random permutation 90.65%, ensemble 99.51%. Established matching, not token generator or H3. |
| 27 | Pure checkpoint conditional generator | Reduced strict zero-anchor synthesis pilot failed. Heterogeneous canonical NMSE .73221 vs matched homogeneous .65126, full12 nearest .15340, target-trained .04525. Heterogeneous loses on every family to matched homogeneous and same4 interpolation. No hypernetwork or PCA tuning. |
| 28 | Useful diversity | Failed all-family criterion. Coverage6 .45031 mean NMSE vs nearest6 .50626, random6 5.28512, full12 .60223; coverage loses to nearest on product family (.73589 vs .65172). Random subset has large errors. |
| 29 | Donor trajectory alignment | Failed. Aligned .40372 vs unaligned .56101, hold .32951, self extrapolate .31052, continued .04525. Alignment reduces harm but does not beat hold. |
| 30 | Learned optimizer in function space | Reduced weight-delta ensemble proxy only; gate failed. Mean aligned .30408 vs hold .32951 and self .31052, but softsign .21323 vs self .17479; continued .04525 overall. No learned function-space optimizer, no matched full source-cost ledger. |
| 31 | Training-process identification | Partial identifiability proof/experiment. Scaling objective and inversely scaling LR preserves trajectory (median max difference 1.11e-16). Known LR one-step actions median relative MSE 5.77e-31. No calibration classifier, momentum inference or gap reconstruction. |
| 32 | Nonlinear local secant | Partial. Symmetric secant median HVP relative error .7683 across 4/16/48 probes; diagonal oracle .7974, BFGS 1.6449. 48-probe ReLU symmetric .3208, tanh .6877. Not accurate general nonlinear reconstruction. Exact diagonal oracle is privileged, not Fisher baseline; no global inversion. |
| 33 | Controlled deep feature composition | Reduced shallow MLP visual pilot failed. Odd+rotated combination strictly excluded from source data. Zero-shot product balanced accuracy 50%; at 20 examples per attribute combination learned ridge 88.80%, random 89.64%, raw RBF 93.00%, scratch 92.17%. |
| 34 | Real pretrained adapters | Not run: no cached adapters; runtime DNS for Hugging Face failed; no paid jobs. |
| 35 | Cross-lineage adapter transport | Not run: depends on licensed weights and matched adapter protocol. |
| 36 | Multimodal source zoo | Not run: no actual paired real audio/vision pretrained bank. Do not relabel synthetic signals as real audio. |
| 37 | Nonlinear head sufficient statistics | Partial, not exact. Local Hessian/gradient reconstruction reduces median logit relative MSE from 1.4504 to .1411, but test loss median .5751 vs masked .5056 and direct .4852. This is local Taylor approximation with explicit data-derived statistics, not checkpoint-only. |
| 38 | Unseen-task information audit | Partial theorem/diagnostic. Identical source evidence and descriptor can admit opposite unseen binary semantics. Paired accuracies sum to 1; worst case <=.5. Six numerical rows demonstrate the ambiguity on source-disjoint digit labels; does not establish a real semantic generator. |
| 39 | Construction grammar | Failed out-of-grammar gate. Sparse polynomial refit recovers in-grammar quadratic and 64-label cubic near machine precision; periodic/discontinuous errors exceed RBF. Across conditions median NMSE .3350 sparse vs .2643 tuned RBF. |
| 40 | Parameter-scale audit | Blocked by failed upstream quality gates; no 100k–1M scale claims. |
| 41 | Complete lifecycle accounting | Restricted pilot, cost gate failed. Identical outputs; shared sufficient statistics reduce cached numeric payload ~12–43x, total wall time not 10x faster. Three exports replayed exactly. No peak memory, raw-input preprocessing in export, disk timing or V1 independent domain workloads. |
| 42 | Independent final replication | Blocked: requires genuinely independent external evaluator and three successful distinct families. Do not mark an internal repeat independent external replication. |

## Key tables

### 27, strict zero-anchor generation
Mean query NMSE across 18 task draws per family (three source populations, six angles). No target anchor, target example, or target optimization in generation. Shared task family labels and angular descriptors are provided. Full12 nearest uses 12 unique source conditions; matched methods share four condition identities but homogeneous auxiliaries necessarily have more target-family exposure. This limits strict H1 interpretation.

| Family | Heterogeneous canonical | Homogeneous canonical | Same4 interpolation | Target-trained reference |
|---|---:|---:|---:|---:|
| product | .769523 | .746104 | .346635 | .040165 |
| sine | .695382 | .581264 | .214184 | .056185 |
| softsign | .731729 | .626417 | .253778 | .039398 |

### 41, 12 target subset heads per split
Median aggregate time (three seeds x three counterbalanced passes) includes common prep, setup, head fitting, in-memory NPZ serialization/reload and query validation. Compare both methods on the same query and support. Reference prediction calculation performed outside timers for both. The models take standardized numeric inputs.

| Dataset | Direct refit total ms | Shared statistics total ms | Direct cached payload B | Shared payload B |
|---|---:|---:|---:|---:|
| cancer | 23.622 | 30.600 | 162384 | 10584 |
| diabetes | 11.497 | 13.701 | 123600 | 10192 |
| digits | 70.681 | 69.336 | 593304 | 13720 |

## Mathematical conclusions and limitations

- For quadratic training with known step size, deliberately informative full-rank probes identify the objective action; if LR is unknown, scaling the objective and dividing LR by the same positive constant yields identical trajectories. This is an elementary identifiability observation, not a novel theorem. Checkpoints cannot uniquely determine the objective without further assumptions.
- Geometric source selection and symmetry alignment improve some controls but do not establish general transfer. Source conditions and source-task families in 27 are artificial, fixed-width and low scale. Source models are independently trained within each zoo. Generator data are checkpoint weights and angle/family metadata only. Target references are trained separately; 29–30 explicitly receive an early target model, not a strict zero-anchor track. The target early trajectory resets Adam at step 10, while source early histories use a continuous 20-step fit; this is a confound for forecast comparison. Source timing returned by bank fitting was not retained in the CSV, so lifecycle comparisons for 27–30 are unavailable.
- Experiment 32 compares local gradient secants to an exact autograd Hessian on the training objective; diabetes target standardization uses the whole dataset, but held-out data are not scored in this local derivative experiment. No global curvature recovery. The data-derived Hessian in 37 is not recovered from weights.
- Experiments 23/24 and 27/29/30 share some comparator rows. Three data splits on the same benchmark are not independent datasets. The 33 source exposure is excluded by combination, not unseen underlying digit identity. There are no statistically independent external tests or claims of statistical significance.
- Protocol was locally frozen in stages before respective scoring. FREEZE.sha256 contains successive protocol hashes; only the final version is retained (prior protocol hashes are historical, not expected to verify against final file). SOURCE_AND_RESULTS.sha256 covers final files. Four focused unit tests pass; full parent repository suite not run. No new method meets all original ORIGIN criteria. Do not merge automatically.

## Reproduce

Python 3.13, NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0, PyTorch 2.10.0 CPU. Install requirements and run:

```sh
python -m unittest test_core -v
python statistics.py
python transfer.py
python generator.py
python objective.py
python visual.py
python lifecycle.py
python lifecycle.py replay
```

Reruns replace corresponding CSVs and lifecycle artifacts; use a fresh directory to preserve the evidence. Timings depend on host. The binary replay models and probes are in the downloadable companion archive; running lifecycle.py regenerates them. No private individual training examples are reconstructed. Use public benchmark data only.

## Literature boundaries

Weight-space learning survey: https://arxiv.org/abs/2603.10090 ; heterogeneous public model hubs: https://arxiv.org/abs/2510.02096 ; adapter composition LoraHub: https://proceedings.colm.cc/paper_files/paper/2024/hash/de0e668df3fe63ec89e5a7e68f3d350f-Abstract-Conference.html . These are starting references, not a complete novelty review. Least squares, Nyström, symmetry matching, secants, inverse optimization and local Taylor approximations are established.
