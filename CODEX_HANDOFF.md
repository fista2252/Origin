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
- Experiment 53 (cross-family transfer, 19 Dec): source-selected 16-atom transfer was GREEN on 7/60 cases; full hand-designed dictionary 42/60; modest MLP 0/60. Transfer used more observations than the comparison methods and still generally lost. This is not atom discovery or H1. See `research/2026-12-19-cross-family-transfer/REPORT.md` on its branch.

## Current execution blocker

A fresh runtime check on 19 Dec used Python 3.13.5 on a CPU container with 3 CPUs and approximately 4.97 GB available RAM. DNS resolution failed for both `github.com` and `huggingface.co`. The GitHub connector could read repository files, but the execution container could not clone the repository or retrieve the public checkpoint corpus. No model experiment was run in this session. Do not claim otherwise. This is recorded as ENV1 in the registry.

## Next discriminating work

1. Restore runtime DNS/network access. Then perform the already-frozen P4 strict-H1 ResNet-18 CIFAR-10 corpus gate: manifest, license/provenance, lineage counts and disjointness, checksums, safe metadata inspection; never deserialize untrusted pickle checkpoints. If P4 fails, reject the corpus and find another small openly licensed corpus. If it passes, run the frozen matched strict-H1 comparison (homogeneous vs heterogeneous generators, retrieval, aligned interpolation, PCA/ridge, random controls and target-trained reference).
2. Five-bank donor replication is already recorded as experiment 47; do not rerun unless a named reproducibility defect is found.
3. For the separate H2/atom track, next require a random 16-atom control and equal total source+target query budget, with executable operator contracts and a held-out semantic family. Do not conflate it with H1.

## Operating rules

- Branch from current `main`; never modify or merge into `main`, and never force-push.
- Freeze method, seeds, controls and gates before scoring. Preserve raw rows, checksums, stdout, versions and resource measurements.
- Distinguish weight-only synthesis, adaptation, pruning, distillation and support-labelled composition in every report.
- Use public data only; no paid compute, external spending, secrets, private samples or unsafe checkpoint deserialization. Keep memory headroom and avoid oversubscription.
- The repository owner decides merges. Never auto-approve or merge a PR.
