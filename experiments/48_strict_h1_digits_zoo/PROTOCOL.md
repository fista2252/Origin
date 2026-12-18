# Experiment 48 — Strict H1 on a locally trained digits model zoo (PRE-REGISTERED)

Written 2026-12-18 before any code was run or any score generated.

## Relation to the registry
Exp 13 (checkpoint transport on digits) and exp 27 (strict zero-anchor conditional generator on a synthetic grammar)
are the closest rows. Neither used a *descriptor-conditioned model zoo of independently initialised networks on a
real dataset* with a learned descriptor->weights map, nor the "task-diversity at matched zoo size" contrast below.
What is genuinely new here: (i) real-data (sklearn digits) zoo of many binary tasks, (ii) hypernetwork synthesis from
aligned zoo weights with zero target information, (iii) H1 contrast defined as task-diverse vs replicate-heavy zoo at the
same number of networks. Everything else (retrieval, interpolation) is a baseline, not a new claim.

## Question
Given a zoo of small MLPs trained on digits binary tasks "digit set S vs rest" (S encoded as a 10-dim indicator),
can a synthesizer that sees ONLY the zoo weights and the task descriptors produce weights for a held-out task S*
(no target labels, no target data, no gradient step on the target, no source data at synthesis) that beat
nearest-descriptor retrieval and aligned interpolation?

## Data and tasks
- sklearn `load_digits` (bundled). Per seed: stratified 60/40 train/test split (random_state = seed).
  Inputs standardised with train-split mean/std (std clamped at 1e-6). This is input preprocessing shared by all
  tasks; it uses no target labels.
- Task pool: every S with |S| in {2,3,4,5}. Label y = 1[digit in S].
- Per seed: draw 20 target tasks (5 of each size 2,3,4,5). Exclude from the zoo pool every target S and every target
  complement (10-S).
- Main zoo: 120 distinct tasks drawn uniformly from the remaining pool (random order = zoo order).
- Architecture: 64 -> 32 (ReLU) -> 1 logit. 2,113 parameters. Training: full-batch Adam lr 1e-2, 400 steps,
  weight decay 1e-4, BCE, PyTorch default init with an independent init seed per network (primary regime "indep").
- Flip augmentation (applies identically to all zoo-based methods): each zoo member (d, W) also yields
  (1-d, W with output weights and bias negated), which computes exactly the complement task.

## Alignment
Hidden-unit permutation alignment by weight matching on [W1 row; b1] (Hungarian, scipy linear_sum_assignment):
align all members to member 0, then 5 rounds of re-aligning every member to the current mean. Output layer permuted
accordingly (flip augmentation is applied after alignment, so it is consistent).

## Methods (each produces one weight vector per target; evaluated on the target task's test split)
1. **SYN (primary synthesizer)**: hypernetwork MLP 10 -> 256 -> 256 -> 2113 (ReLU), trained on the augmented aligned
   zoo pairs (descriptor -> per-coordinate z-scored aligned weights), MSE loss, Adam lr 1e-3, weight decay 1e-5,
   3,000 full-batch steps, torch seed = seed. Output de-standardised to weights.
2. **RIDGE (secondary synthesizer, exploratory, not in gate)**: closed-form ridge from [d, 1] to aligned weights,
   lambda = 1.0.
3. **RET (retrieval)**: the single augmented zoo member with minimal Hamming distance to d*, ties broken by zoo order.
4. **INTERP (aligned interpolation)**: uniform mean of aligned weights of the k=3 nearest augmented members (Hamming,
   ties by zoo order).
5. **MEAN**: mean of all augmented aligned weights (ignores descriptor).
6. **RAND**: an untrained network with PyTorch default init.
7. **TRAINED (upper reference)**: same architecture trained on the target task's train split with target labels.

## Metric
Test-split ROC AUC of the logit (primary), and accuracy at logit threshold 0 (secondary). Per seed, the mean over the
20 targets. The seed is the unit.

## Seeds
5 independent seeds: 0,1,2,3,4 (each controls split, task draws, init seeds, hypernet seed).

## Primary gate (H1-synthesis gate)
PASS iff, in the primary regime (indep init, main 120-task zoo), for **all 5 seeds**:
mean AUC(SYN) > mean AUC(RET) **and** mean AUC(SYN) > mean AUC(INTERP).
PARTIAL if this holds in >= 3 of 5 seeds for both comparisons. FAIL otherwise.

## H1 diversity contrast (secondary gate, pre-registered)
Matched zoo size N = 60 networks, same targets, same SYN recipe:
- HET: the first 60 tasks of the main zoo, one network each (60 distinct tasks).
- HOM: the first 12 of those 60 tasks, 5 independently initialised networks each (12 distinct tasks; replicate 1 is
  the main-zoo member).
H1-contrast PASS iff mean AUC(SYN|HET) > mean AUC(SYN|HOM) in all 5 seeds; FAIL if it holds in < 3 seeds; else PARTIAL.
RET and INTERP are also reported under HET/HOM, not gated.

## Secondary regime (reported, not gated)
"shared": identical pipeline but every zoo/target network starts from one shared init (seeded by seed). Reported to show
how much the init-lineage regime matters; it is not the gate.

## Claim boundary
Toy dataset (8x8 digits), one architecture, one task grammar (set-membership) that is compositional in the descriptor.
A pass would show descriptor-conditioned weight synthesis beats retrieval/interpolation in this grammar; it would not
show generalisation to unseen semantics (exp 38) or to real model zoos.
