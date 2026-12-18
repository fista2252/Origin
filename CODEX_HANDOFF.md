# ORIGIN — agent handoff (canonical)

Updated 18 December 2026. This is the only handoff file. Edit it in place; do not create per-branch copies. Older versions from all 52 branches that had one are archived in [`docs/archive/handoffs/`](docs/archive/handoffs/README.md).

## Start here

1. **[`docs/EXPERIMENT_REGISTRY.md`](docs/EXPERIMENT_REGISTRY.md)**: every experiment and audit already run, with result and status. Check it before starting anything. Do not repeat a finished row.
2. `docs/ORIGINAL_HYPOTHESES.md`, `docs/JOURNEY.md` and `docs/V1_CHECKLIST.md` for what the project is testing.

## Where things stand

- H1 (strict zero-target-information weight synthesis from heterogeneous sources) is **unsupported, not disproven**. Exp 13 and 27 failed their heterogeneous-source gates; exp 48 is narrow zoo-span interpolation, not evidence of new semantics.
- Exp 09 donor compiler works within one synthetic donor bank. Its pair statistics are settled; use the exact sign-flip result (registry row A8). **Do not audit them again.**
- H2 (shared computational substrate) remains **open**. SFS-001 passed only a hand-authored expressivity pilot: one shared typed primitive library expressed addition and image rotation. It did not test automatic discovery, neural-network reconstruction, transfer, or advantage. See `docs/SFS_DOUBTS_AND_EXPERIMENTS.md`.
- Covariance-prior pruning heuristic: gate failed; do not tune it again. Source-input empirical Gram pruning works on digits (DP/DT). It is pruning, not H1.
- The 62 earlier research branches were merged into `main` on 18 December 2026. Their heads are preserved as tags `archive/2026-12-18/<branch>`. New work is branched from current `main` and remains unmerged unless the owner decides otherwise.

## Next work (priority order)

1. **Strict H1 corpus preflight:** ResNet-18 CIFAR-10 model zoo (`weightspacelabs/eval-zoo-resnet18-cifar10`, CC BY 4.0): file manifest, checksums, safe loading (no pickle from untrusted sources), then the fail-closed corpus gate in `audits/strict_h1_corpus_gate_audit/`. Remote Hugging Face access remains blocked in the agent execution environment; do not claim this ran until the actual files are available.
2. **H2 / SFS-002:** automatically infer reusable typed primitives and task graphs from input/output traces on held-out tasks, without human task-specific operation labels. Compare against a generic typed DSL/program-synthesis baseline and symbolic regression. The SFS-001 CPU pilot used the bundled scikit-learn digits dataset and did not require network access.
3. Revisit experiment 49 only with a newly frozen protocol and the strong all-donor ridge/logistic and tuned kernel baselines specified in `docs/SWARM_CRITIQUE_2026-12-18.md`. Experiment 47's five-bank replication is complete; do not repeat it.

## Rules

- Branch from current `main`. Add one row to the registry for any new result, in the same branch.
- Freeze protocol, seeds and gates before scoring. Preserve negative results and raw rows.
- Report only what actually executed, with command, Python version and stdout.
- Keep strict H1 separate from adaptation, pruning, distillation and few-shot composition.
- No paid compute, private data, secrets or untrusted checkpoint deserialization. The owner decides merges.
