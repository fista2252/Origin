# Exp 55 protocol (written before any score; never edited after the first run)

Written: 2026-12-19, before run.py was executed. Deviations go in README.md only.

## Question
Does reusing a zoo of small CIFAR-10 CNNs beat training from scratch on new binary image tasks with 32 or 128 labels?
Which way of combining donors works best?

## Data
CIFAR-10 (local npz from the HF uoft-cs/cifar10 mirror). Per seed s in {0,1,2}: rng(s) picks 2 HELD-OUT classes; the
other 8 are SEEN. The train split is shuffled with rng(s) and split into DONOR POOL (first 30,000 images; held-out
classes removed) and TARGET POOL (remaining 20,000). Donors never see the target pool, the test split or held-out classes.
Support sets come from the target pool; query = all test-split images of the task's classes.

## Donor zoo (per seed; arch = 3 conv blocks 32/64/128 ch, BN+ReLU+maxpool, GAP, 128-d penultimate, linear head)
Trained bank (16 donors), each trained 6 epochs, Adam 2e-3, batch 256, random flip, on the donor pool (seen classes):
- 8 one-vs-rest donors (one per seen class, 1 logit);
- 4 superclass donors (1 logit each): animal-vs-vehicle, 4-legged-mammal-vs-rest, {airplane,ship} vs rest,
  {bird,frog} vs rest, each restricted to seen classes (if a side becomes empty, the donor is replaced by OvR of seen class index (k mod 8) with a different init);
- 4 multi-class donors on random subsets of 4 seen classes (4 logits each).
Total logit columns = 8+4+16 = 28. Responses: logits clipped to [-12, 12] (frozen fix from exp 54). Features: 128-d penultimate.
Control banks (same arch and count): RANDOM = untrained init; UNRELATED = same 16 tasks trained on pixel-permuted images
(one fixed random permutation of the 32x32 positions per seed), same epochs.
Budget justification: 16 x 6 epochs x ~24k images x 2 banks fits about 5-8 min/seed on a GTX 1660 Ti.

## Target tasks (per seed)
- Family A (in-library, seen classes only): 6 tasks, each = two disjoint random groups of 1-2 seen classes, rng(1000+s).
  Tasks that exactly equal a donor's OvR task are not possible (both sides are subsets of seen classes, not "rest").
- Family B (novel): for each held-out class h, 2 tasks h vs a random seen class (4 tasks), plus held-out vs held-out (1 task) = 5 tasks.
- Support n in {32, 128}, balanced; 2 support draws per (task, n). Query = test split of those classes.

## Methods (score = test AUC)
1. `compiler`: exp 09 `compiler.solve/candidates/predict` unchanged, on the 28 clipped logit columns, y in {0,1}.
2. `dense_logit`: StandardScaler + LogisticRegressionCV(alphas=logspace(-3,3,7), cv=4-fold stratified, scoring=roc_auc, L2) on all 28 logits.
3. `feat_probe`: same LogisticRegressionCV on the concatenated 16x128 = 2048 penultimate features.
4. `finetune`: donor with the best single-column support AUC (|AUC-0.5|, sign-agnostic) is copied, head replaced by a new
   1-logit linear layer, all layers trained 60 Adam steps lr 5e-4 (head lr 5e-3) on the support set (full batch, flips).
5. `scratch`: same arch from random init, 150 Adam steps lr 2e-3, wd 5e-4, flips, full batch.
6. `pixel`: StandardScaler + LogisticRegressionCV (same grid) on flattened pixels (3072).
Controls: `rand_dense`, `rand_probe`, `unrel_dense`, `unrel_probe` = methods 2/3 on the RANDOM / UNRELATED banks.
No method sees the query set when fitting or tuning.

## Unit and statistics
Seed is the unit. For each (seed, family, n) take the median AUC over the 12 (A) or 10 (B) episodes per method.

## Gate (pre-registered)
REUSE = {compiler, dense_logit, feat_probe, finetune}. BEST = the REUSE method with the highest median in that cell
(note: selecting the best on test medians is optimistic; the single-method results are reported too).
- PRIMARY (family A): in all 3 seeds and both n, median(BEST) > median(scratch) AND > median(pixel). 6/6 cells -> PASS.
- SECONDARY (family B): the same rule on family B.
- CONTROL: dense_logit (trained) > rand_dense and > unrel_dense medians in all seeds x n x families (validates donors).
- STRICT single-method check (reported, not gated): dense_logit alone vs scratch and pixel, same rule.
- DESCRIPTIVE: which REUSE method wins each cell; compiler vs dense_logit paired per-seed median delta.
Verdict: PASS if PRIMARY and SECONDARY pass; PARTIAL if only PRIMARY passes; FAIL if PRIMARY fails.
Runtime cap ~60 min; if exceeded, seeds that finished are reported and the gate is marked incomplete.
