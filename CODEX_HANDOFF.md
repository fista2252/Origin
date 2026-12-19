# ORIGIN — agent handoff (canonical)

Updated 19 December 2026. This is the only handoff file. Edit it in place; do not create per-branch copies. Older handoffs are archived in `docs/archive/handoffs/`.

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
- XF1 (cross-family transfer, 19 Dec; registered on its branch as "Experiment 53", renumbered to avoid the clash with experiments/53_all_donor_baseline): source-selected 16-atom transfer was GREEN on 7/60 cases; full hand-designed dictionary 42/60; modest MLP 0/60. Transfer used more observations than the comparison methods and still generally lost. This is not atom discovery or H1. See `research/2026-12-19-cross-family-transfer/REPORT.md` on its branch.

## Current execution blocker

A fresh runtime check on 19 Dec used Python 3.13.5 on a CPU container with 3 CPUs and approximately 4.97 GB available RAM. DNS resolution failed for both `github.com` and `huggingface.co`. The GitHub connector could read repository files, but the execution container could not clone the repository or retrieve the public checkpoint corpus. No model experiment was run in this session. Do not claim otherwise. This is recorded as ENV1 in the registry. **The owner's PC does not have this problem:** Windows, GTX 1660 Ti, venv with torch 2.14 CUDA. It reached Hugging Face on 19 Dec (CIFAR-10 from `uoft-cs/cifar10`) and ran exps 47–55 there. On that GPU, run BatchNorm with cuDNN disabled for about a 10× speedup (exp 55).

## Next discriminating work

0. **Read `docs/NOVELTY_REVIEW_2026-12-19.md` first.** Results 47–55 confirm published findings, so never present them as discoveries; cite the prior work. The research question is a **mixed-modality** library against adapting one large model, on accuracy per unit of total compute. Required baselines: linear probe on the best single encoder, LoRA, in-context learning with a large multimodal model, LogME/Model Spider rank-then-fuse, RouteFM, AutoGluon-MM, and the most-downloaded model. Verify the review's [M] and unverified citations before publishing.
0. **Priority, model-library track:** repeat exp 55 with hundreds of real pretrained models from public hubs (vision first, then text). Add a learned router that picks which models to run, scored on accuracy against compute. Add tuned scratch and fine-tuning baselines and more held-out concepts.
1. Restore runtime DNS/network access. Then perform the already-frozen P4 strict-H1 ResNet-18 CIFAR-10 corpus gate: manifest, license/provenance, lineage counts and disjointness, checksums, safe metadata inspection; never deserialize untrusted pickle checkpoints. If P4 fails, reject the corpus and find another small openly licensed corpus. If it passes, run the frozen matched strict-H1 comparison (homogeneous vs heterogeneous generators, retrieval, aligned interpolation, PCA/ridge, random controls and target-trained reference).
2. Five-bank donor replication is already recorded as experiment 47; do not rerun unless a named reproducibility defect is found.
3. For the separate H2/atom track, next require a random 16-atom control and equal total source+target query budget, with executable operator contracts and a held-out semantic family. Do not conflate it with H1.

## Operating rules

- Branch from current `main`; never modify or merge into `main`, and never force-push.
- Freeze method, seeds, controls and gates before scoring. Preserve raw rows, checksums, stdout, versions and resource measurements.
- Distinguish weight-only synthesis, adaptation, pruning, distillation and support-labelled composition in every report.
- Use public data only; no paid compute, external spending, secrets, private samples or unsafe checkpoint deserialization. Keep memory headroom and avoid oversubscription.
- The repository owner decides merges. Never auto-approve or merge a PR.


## Atom/H2 exploratory CPU batch (19 Dec 2026)

New branch-local result: `research/sfs-006-max-operator-generalisation`. This is an eight-seed synthetic PCA source-basis test with random-basis, polynomial-ridge and RBF controls. See `REPORT.md` and `results.csv` on this branch. These results are exploratory only: source and target share a latent function family; they do not demonstrate blind primitive discovery, neural-network construction or weight synthesis. Do not merge or promote without independent review.
