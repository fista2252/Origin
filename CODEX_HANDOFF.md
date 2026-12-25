# ORIGIN — agent handoff (canonical)

Updated 25 December 2026. This is the only handoff file. Edit it in place; do not create per-branch copies. Older handoffs are archived in `docs/archive/handoffs/`.

## Project paused (25 December 2026)

The owner paused the project after exp 59. **Do not start new experiments unless the owner resumes it.** The status of every research wing is at the top of [`docs/EXPERIMENT_REGISTRY.md`](docs/EXPERIMENT_REGISTRY.md).

## Start here

1. **[`docs/EXPERIMENT_REGISTRY.md`](docs/EXPERIMENT_REGISTRY.md)**: check every experiment before proposing another; do not repeat a finished gate.
2. `docs/ORIGINAL_HYPOTHESES.md`, `docs/JOURNEY.md`, `docs/V1_CHECKLIST.md` and `docs/IDEAS_BACKLOG.md` define scope and claim boundaries.

## Evidence and decisions

- **Strict H1** (heterogeneous source weights produce complete target weights with zero target examples, anchors, updates, pruning, distillation or target-guided selection) remains unsupported, not disproven. Experiments 13 and 27 failed against homogeneous controls; the digits result 48 is narrow and does not settle heterogeneous advantage.
- **H2 / reusable computational substrate** remains open. Function algebra and donor composition demonstrate reuse under supplied representations/support data; they do not show automatically discovered atoms that generate arbitrary neural weights.
- **Adaptation/composition** must remain separate from H1. Exp 09 and exp 47 use target support labels. DP/DT are pruning. Cross-architecture affine bridges are distillation-like. None is strict weight-only synthesis.
- Exp 09 pair statistics are settled; use exact sign-flip result A8. Do not re-audit those statistics.
- Covariance-prior pruning failed its frozen gate; do not tune that heuristic again. Empirical source-input Gram pruning is a separate pruning result.
- **Model-library track (main positive result, 19 Dec):** exps 47, 50, 51, 53, 54 and 55 show that reusing trained donors through their outputs beats scratch training with few labels. That includes real CIFAR-10 CNNs and unseen classes (exp 55). A dense regularised combiner over all donor outputs is the default on real data; sparse selection only wins in-grammar. Exp 52: weight-space merging fails. Do not repeat these; scale them instead.
- **Scaling and diversity (exps 56–57, Kaggle):** a same-dataset CIFAR-10 library saturates at ~32 donors with 32 labels but keeps helping with more labels (64 vs 16 donors: −28% unseen-class error at 2,048 labels). Swapping in CIFAR-100/SVHN donors never beats same-domain donors at equal count: relevance matters more than diversity. Small-CNN zoos are now exhausted; do not run more of them.
- **Library vs one foundation model (exp 58, Kaggle, 22 Dec): gate PASSED.** 24 frozen timm models on 6 image datasets, 5/10/25 shots. Top-3 routing by support-set CV with concatenated features beats the best of (CV-selected single model, DINOv2-B linear, DINOv2-B fine-tuned) on 5/6 datasets, 45/54 paired episodes vs fine-tuning. Stacking all 24 fails (3/6). The edge over fine-tuning is +6.8 points at 5 shots and −0.5 at 25 shots; ~3× inference parameters.
- **Library vs fine-tuning the same models (exp 59, Kaggle, 22 Dec): NEGATIVE.** Fine-tuning the 3 models the library selects and averaging them scores .840 against .804 for the frozen library, at equal inference cost (library wins 1/6 datasets; 6/18 episodes at 5 shots). This supersedes exp 58's win over fine-tuning. Do not claim frozen reuse replaces fine-tuning. Whether the *selection* helps is untested.
- **SFS atoms closed (exps 60–61, Kaggle, 22 Dec): NEGATIVE.** 1-D atom libraries fail all 7 gates (held-out families 1/24, beat fine-tuning 0/24). Real test: 50 aligned MLPs per population share no neuron codebook (one network already needs all 256 codes; K grows ~linearly with networks) and no low-rank subspace in deep layers. Do not rerun atom/codebook/subspace searches on networks trained from scratch. Any further 'atoms' work belongs in the library wing (pretrained models, adapters).
- XF1 (cross-family transfer, 19 Dec; registered on its branch as "Experiment 53", renumbered to avoid the clash with experiments/53_all_donor_baseline): source-selected 16-atom transfer was GREEN on 7/60 cases; full hand-designed dictionary 42/60; modest MLP 0/60. Transfer used more observations than the comparison methods and still generally lost. This is not atom discovery or H1. See `research/2026-12-19-cross-family-transfer/REPORT.md` on its branch.

## Current execution blocker

A fresh runtime check on 19 Dec used Python 3.13.5 on a CPU container with 3 CPUs and approximately 4.97 GB available RAM. DNS resolution failed for both `github.com` and `huggingface.co`. The GitHub connector could read repository files, but the execution container could not clone the repository or retrieve the public checkpoint corpus. No model experiment was run in this session. Do not claim otherwise. This is recorded as ENV1 in the registry. **The owner's PC does not have this problem:** Windows, GTX 1660 Ti, venv with torch 2.14 CUDA. It reached Hugging Face on 19 Dec (CIFAR-10 from `uoft-cs/cifar10`) and ran exps 47–55 there. On that GPU, run BatchNorm with cuDNN disabled for about a 10× speedup (exp 55).

## Next discriminating work

0. **Read `docs/NOVELTY_REVIEW_2026-12-19.md` first.** Results 47–55 confirm published findings, so never present them as discoveries; cite the prior work. The research question is a **mixed-modality** library against adapting one large model, on accuracy per unit of total compute. Required baselines: linear probe on the best single encoder, LoRA, in-context learning with a large multimodal model, LogME/Model Spider rank-then-fuse, RouteFM, AutoGluon-MM, and the most-downloaded model. Verify the review's [M] and unverified citations before publishing.
0. **First test if the project resumes:** fine-tune and average a fixed trio (DINOv2, CLIP, SigLIP) on the exp 59 episodes, and compare with the library's picks (.840). Reuse `experiments/59_equal_compute` and `kaggle/exp59.py`. If the picks do not win, close the library wing.
0. **Then:** a mixed-modality library (image + text + audio models for one task), then hundreds of models with a learned router scored on accuracy against compute.
1. Restore runtime DNS/network access. Then perform the already-frozen P4 strict-H1 ResNet-18 CIFAR-10 corpus gate: manifest, license/provenance, lineage counts and disjointness, checksums, safe metadata inspection; never deserialize untrusted pickle checkpoints. If P4 fails, reject the corpus and find another small openly licensed corpus. If it passes, run the frozen matched strict-H1 comparison (homogeneous vs heterogeneous generators, retrieval, aligned interpolation, PCA/ridge, random controls and target-trained reference).
2. Five-bank donor replication is already recorded as experiment 47; do not rerun unless a named reproducibility defect is found.
3. For the separate H2/atom track, next require a random 16-atom control and equal total source+target query budget, with executable operator contracts and a held-out semantic family. Do not conflate it with H1.

## Operating rules

- Branch from current `main`; never modify or merge into `main`, and never force-push.
- Freeze method, seeds, controls and gates before scoring. Preserve raw rows, checksums, stdout, versions and resource measurements.
- Distinguish weight-only synthesis, adaptation, pruning, distillation and support-labelled composition in every report.
- Use public data only; no paid compute, external spending, secrets, private samples or unsafe checkpoint deserialization. Keep memory headroom and avoid oversubscription.
- The repository owner decides merges. Never auto-approve or merge a PR.
