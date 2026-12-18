# ORIGIN — agent handoff (canonical)

Updated 18 December 2026. This is the only handoff file. Edit it in place; do not create per-branch copies. Older versions from all 52 branches that had one are archived in [`docs/archive/handoffs/`](docs/archive/handoffs/README.md).

## Start here

1. **[`docs/EXPERIMENT_REGISTRY.md`](docs/EXPERIMENT_REGISTRY.md)**: every experiment and audit already run, with result and status. Check it before starting anything. Do not repeat a finished row.
2. `docs/ORIGINAL_HYPOTHESES.md`, `docs/JOURNEY.md` and `docs/V1_CHECKLIST.md` for what the project is testing.

## Where things stand

- H1 (strict zero-target-information weight synthesis from heterogeneous sources) is **unsupported, not disproven**. Every strict test lost to homogeneous sources (exp 13, exp 27).
- Exp 09 donor compiler works within one synthetic donor bank. Its pair statistics are settled; use the exact sign-flip result (registry row A8). **Do not audit them again.**
- Covariance-prior pruning heuristic: gate failed; do not tune it again. Source-input empirical Gram pruning works on digits (DP/DT). It is pruning, not H1.
- All 62 research branches were merged into `main` on 18 December 2026. Branch heads are preserved as tags `archive/2026-12-18/<branch>`.

## Next work (priority order)

1. **Fix the execution environment.** The agent container cannot resolve github.com or huggingface.co, so nothing can be executed. Without it, do not start literature or arithmetic re-audits as substitutes; report the blocker and stop.
2. ResNet-18 CIFAR-10 model zoo (`weightspacelabs/eval-zoo-resnet18-cifar10`, CC BY 4.0): file manifest, checksums, safe loading (no pickle from untrusted sources), then the fail-closed corpus gate in `audits/strict_h1_corpus_gate_audit/`. If it passes, run the frozen strict H1 comparison.
3. Five-bank donor replication of exp 09 using the seed plan in `audits/five_bank_hierarchical_rng/`.

## Rules

- Branch from current `main`. Add one row to the registry for any new result, in the same branch.
- Freeze protocol, seeds and gates before scoring. Preserve negative results and raw rows.
- Report only what actually executed, with command, Python version and stdout.
- Keep strict H1 separate from adaptation, pruning, distillation and few-shot composition.
- No paid compute, private data, secrets or untrusted checkpoint deserialization. The owner decides merges.


## Added 18 Dec 2026 — parallel substrate-claim audit

- Branch: `research/parallel-substrate-audit-2026-12-18` (based on main `9c0459bdefdd0563f29785a4c84bae8f4fa271f8`).
- Ran 50 independent synthetic CPU cases with 30 worker threads; Python 3.13.5, NumPy 2.3.5. Artifacts: `audits/parallel_substrate_audit_2026-12-18/`.
- Key falsifications: SCALE composition is multiplication, not additive; fixed 1,024-probe fingerprints can miss adversarial differences; zero trainable parameters can hide substantial primitive payload/compute; sigmoid(QK)*V is not softmax attention.
- Alpha-renaming passed only a tiny 4-node graph check. Symbolic discovery and decoder results remain basis/template-conditioned toy demonstrations. This audit provides no H1 or general neural-weight synthesis evidence.
- Preserve this branch for review; do not merge automatically. Main remains untouched.


## Added 18 Dec 2026 — blind discovery preflight

- Preregistered benchmark design and ran 15 MLP baseline trials across Bessel J0, modular arithmetic, and softmax attention. Artifacts: `audits/blind_discovery_preflight_2026-12-18/`.
- Median MSE: Bessel 0.07795; modular 10.1823; attention 0.03051. This is a baseline preflight only; the blind discoverer has not yet been implemented or scored.
- Critical next step: implement a query-limited discoverer in a separate process with target names/source hidden, log all queries, and compare under matched query/tuning budgets with MLP, generic symbolic, oracle and fully-costed lookup baselines.


## Added 18 Dec 2026 — three-discoverer exploratory run

- Ran mathematical-program search, behavioural/invariance probing, and MDL candidate selection across three synthetic function families: 9 primary and 6 transfer runs. Artifacts: `audits/three_discoverers_exploratory_2026-12-18/`.
- All three recovered exact modular and normalized-exponential weighted-sum candidates, including changed modular parameters and six-item weighted-set transfer. MDL selected a smaller scalar quadrature candidate but extrapolated worse (MSE 0.00304 on the disjoint range).
- **Not a blind-discovery result:** the shared candidate grammar already contained the target structures; target/evaluator and discoverers shared one Python runtime; logs retained query tags/counts/shapes, not exact numeric inputs. Treat as exploratory grammar-conditioned identification only. No new primitive, neural architecture, neural weight generation, or strict H1 evidence.
- Next: separate evaluator and discoverer processes, exact query I/O logs, frozen matched budgets and code-length scheme, plus out-of-grammar targets and adversarial tests.

## Added 18 Dec 2026 — 64-trial parallel grammar stress batch

- Ran 48 discoverer trials (math search, behavioural probing, MDL; 8 synthetic functions × 2 seeds) plus 16 MLP references. Discoverer concurrency: 24 workers; MLP concurrency: 16 workers.
- Artifacts: `audits/parallel_grammar_stress_2026-12-18/`; scorecard rules: `docs/EXPERIMENT_SCORECARD_RULES.md`.
- Strongest results: MDL passed both in-domain and wider-domain gates on polynomial interaction and cubic cross; behavioural selection passed cubic cross. Several other tasks were yellow in-domain but failed extrapolation.
- **Exploratory only:** supplied grammar contains useful target operations; no evaluator isolation; query counts differ (160 vs 224); exact query logs not retained; two seeds only; FLOPs/peak memory not measured. This is not blind primitive discovery, neural weight generation, or H1 evidence.
- Use the shared scorecard rules on future runs; report worst seed and extrapolation separately. Do not compare green/yellow/red labels across batches unless protocols and budgets match.
- Next: isolated evaluator, hidden out-of-grammar targets, exact query I/O logs, matched budgets, transfer to a different semantic family, full cost accounting.
