# Exp 55: CIFAR-10 model zoo — reuse vs scratch with few labels

## Question
Does reusing a zoo of small trained CNNs beat training from scratch on new binary CIFAR-10 tasks with 32 or 128
labels, including tasks with classes no donor ever saw? Which way of combining donors works best? The design and
gate are in `PROTOCOL.md`, written before any score existed.

## What ran
- `python run.py` (seeds 0,1,2) writes `results.csv` (1,320 rows = 3 seeds x 11 tasks x 2 n x 2 draws x 10 methods),
  `donor_diagnostics.json` and `run.log`. `python analyze.py` writes `summary.json`, `table.md` and `analyze.log`.
- Per seed: 2 held-out classes (seed 0: frog, horse; seed 1: deer, dog; seed 2: bird, horse). 3 banks of 16 donors
  each (trained, random-init, pixel-permuted "unrelated"), each a 3-block CNN. Trained donors reach a median own-task test AUC
  of 0.944-0.961. Random donors: 0.47-0.48. Unrelated donors: 0.87 on permuted inputs.
- The exp 09 `compiler.candidates/solve/predict` are imported unchanged and run on 28 clipped logit columns.
- Versions: Python 3.13.15, torch 2.14.1+cu126 (GTX 1660 Ti), numpy 2.5.5, scikit-learn 1.10.0, scipy 1.18.1.
  Wall time: about 6.5 min per seed (about 3 min of that is bank training), about 20 min total.

## Result: gate = **PASS** (PRIMARY 6/6, SECONDARY 6/6, CONTROL 12/12)
Per-seed median test AUC. Full table in `table.md`.

| cell (seed fam n) | dense_logit | feat_probe | compiler | finetune | scratch | pixel |
|---|---|---|---|---|---|---|
| A, n=32 (s0/s1/s2)  | .981/.981/.975 | .981/.976/.971 | .968/.963/.971 | .951/.937/.934 | .888/.910/.889 | .744/.753/.782 |
| A, n=128            | .985/.984/.987 | .985/.983/.983 | .979/.984/.980 | .977/.972/.970 | .939/.952/.941 | .819/.834/.836 |
| B, n=32 (novel)     | .863/.851/.982 | .852/.846/.981 | .781/.835/.967 | .818/.823/.931 | .808/.771/.867 | .624/.662/.696 |
| B, n=128 (novel)    | .911/.912/.988 | .924/.920/.986 | .873/.860/.986 | .906/.892/.978 | .869/.866/.951 | .717/.724/.819 |

- **Reuse beats scratch and pixels everywhere.** The best reuse method beats the scratch CNN and pixel logistic in 6/6 cells
  for both family A (in-library) and family B (novel classes). The pre-specified single methods `dense_logit` and
  `feat_probe` also pass 6/6 on both families, so the result does not depend on picking the best method after the fact.
  Paired median gain of dense_logit over scratch: +0.07 to +0.10 AUC at n=32, +0.02 to +0.05 at n=128.
- **The gain comes from trained donors.** dense_logit beats the random and unrelated banks in 12/12 cells. feat_probe
  does too, in 12/12.
- **Which combination wins:** dense L2 logistic over all donor logits was best in 8/12 cells, the feature probe in 3/12,
  the sparse compiler in 1/12 and fine-tuning in 0/12. Compiler minus dense_logit has a paired median of -0.003 to -0.063.
  It is never meaningfully positive, and it is worst on novel classes (family B, n=32: -0.01 to -0.06). Feature probe vs dense
  logits is a tie (|delta| <= 0.015). Fine-tuning the best-matching donor is below both dense readouts in every cell.
  This repeats exp 54: on real data the value is in the donors, and a dense readout beats sparse selection.

## Claim boundary
On CIFAR-10 with 16 small CNN donors, a dense linear readout of a frozen model zoo beats training from scratch
on new binary tasks with 32-128 labels. This includes tasks with a class no donor saw. It also beats sparse 1-3 donor
selection. This is one dataset, one architecture, and binary tasks only. It does not test zoo scale (more donors),
cross-domain donors, or harder novel tasks.

## Deviations from PROTOCOL.md
- Implementation fix, made before any score was produced: cuDNN BatchNorm kernels were about 10x slower than PyTorch's
  native kernels on this GPU and driver (profiled at 90% of step time). Profiling found this after the first launch, which was killed during bank
  training with no scores written. `BN` now calls the same BatchNorm with cuDNN turned off for that layer. The math is unchanged.
- `analyze.py` was first written with pandas, which is not installed. It was rewritten with numpy/csv, with the same rules.
- No other deviations.

## Caveats
- The "unrelated" control is pixel-permuted CIFAR with the same labels. It still learns the same classes (own-task AUC 0.87),
  so it is a weak "unrelated" control. It mainly removes spatial structure. Trained donors still beat it everywhere.
- Family B is small: 5 tasks per seed, and only 1 is held-out vs held-out. Many B tasks are held-out animal vs a seen
  vehicle, which the animal-vs-vehicle donor nearly solves (seed 2: held-out bird/horse vs vehicles gives AUC 0.98).
  The hardest novel cases (seeds 0 and 1) give smaller margins over scratch: +0.02 to +0.06 at n=128.
- BEST is selected on test medians, which is optimistic. The single-method checks remove this concern.
- Scratch and finetune use fixed step counts with no tuning, so a tuned scratch CNN could narrow the gap. Pixel logistic is weak.
- 3 seeds, 2 support draws per task. AUC on the full test split for the task's classes (2,000-4,000 images).
- No model weights are saved (`.gitignore` excludes `*.pt`).
