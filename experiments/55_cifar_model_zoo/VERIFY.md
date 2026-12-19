# Exp 55 adversarial verification

Verdict: **CONFIRMED WITH CAVEATS**. Status PASS stands.

## Checks run
- **Protocol before results:** PROTOCOL.md mtime 17:43:52, the same as .gitignore. run.py was last edited at 18:01, which matches the recorded BN deviation. results.csv was written at 18:20 and analyze.py/summary at 18:21. The gate text in PROTOCOL.md matches what analyze.py applies: BEST over {compiler, dense_logit, feat_probe, finetune} must beat both scratch and pixel on per-seed medians, and the control is dense_logit > rand_dense and > unrel_dense. There is no git history, so the mtimes are the only evidence of order.
- **Recompute from results.csv:** independent script. 1,320 rows; 12 episodes per A cell and 10 per B cell. PRIMARY 6/6, SECONDARY 6/6, CONTROL 12/12. dense_logit wins 8, feat_probe 3, compiler 1 and finetune 0 of the 12 cells. Single-method rule: dense_logit 12/12, feat_probe 12/12, finetune 12/12, compiler 10/12. Every median in the headline matches table.md.
- **Paired deltas (per-seed median of episode differences):**
  - dense minus scratch at n=32: +0.058 to +0.102. The claim says +0.07 to +0.10; seed 1 B is +0.058.
  - dense minus scratch at n=128: +0.017 to +0.048, which matches.
  - compiler minus dense: 0.000 to -0.063. The claim says -0.003 to -0.063; seed 2 A n=32 is 0.000.
  - feat_probe minus dense: |d| <= 0.015, which matches.
- **Leakage:** checked by recomputing the splits.
  - Donor pool and target pool share 0 images for all seeds.
  - The donor pool contains 0 held-out images for seeds 0/1/2 (held-out classes 6,7 / 4,5 / 2,7).
  - Superclass and multi-class donors are intersected with or drawn from seen classes only. For example, in seed 0 the {bird, frog} donor becomes {bird} vs rest.
  - Support sets come from the target pool and queries from the test split. There are 0 exact duplicates between CIFAR train and test.
  - All CV (LogisticRegressionCV with 4-fold StratifiedKFold) is fit on the support set only.
- **Independent rerun of seed 2:** scratchpad copy of run.py with outputs redirected; nothing in the repo was overwritten. It took 464 s. Support draws differ from the original because `ep_seed = seed*10000 + len(rows)` depends on whether seeds 0 and 1 ran first. It still reproduced the result:
  - All 4 seed-2 cells pass the gate, and the control passes 4/4.
  - dense_logit medians: A32 .978 (original .975), A128 .987 (.987), B32 .972 (.982), B128 .989 (.988).
  - scratch medians: .878, .947, .881, .951.
  - The best method flipped to feat_probe in B32 (.974 vs .972).
  - Donor own-task AUC: .961 (original .961).
- **Slowness claim:** timed one real `train_donor` epoch (24k images). With cuDNN BN on it took 8.0 s; with it off, 1.0 s after warmup. That confirms the claimed roughly 8-10x. A synthetic constant-shape benchmark showed no difference (0.88 s vs 0.89 s), so the slowdown appears tied to the real loop. The exact trigger was not isolated.

## Issues and caveats (beyond README)
1. Two delta ranges in the headline are slightly overstated (see above). Neither changes the gate.
2. The UNRELATED bank is trained on pixel-permuted images but applied to **unpermuted** images for the reuse scores. So the control measures "features from a mismatched input domain". The 0.87 own-task AUC is measured on permuted test images.
3. The scratch and finetune step counts and learning rates are fixed and untuned, as the protocol says. The smallest margin is seed 0 B n=128: dense .911 vs scratch .869, and the paired delta is only +0.017. A tuned scratch baseline could close the gap on the hard B cells at n=128. It is unlikely to close it on A or at n=32.
4. Episode seeds depend on run order (`len(rows)`), so a single-seed rerun does not reproduce the exact support draws.
5. The scope limits in the README stand: one dataset, one architecture, binary tasks, 3 seeds, a small B family, and many B tasks are animal vs vehicle.
