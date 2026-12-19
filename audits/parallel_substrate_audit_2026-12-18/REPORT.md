# Parallel substrate-claim audit (2026-12-18)

## Scope
Independent CPU-only synthetic falsification campaign against claims in the proposed A–D summary and C5–C7/D4 follow-up. This is **not** an H1 checkpoint experiment, neural-network weight-synthesis demonstration, or proof of a new substrate. No network downloads, paid compute, private data, or checkpoint deserialization.

## Execution
- Runner: `audits/parallel_substrate_audit_2026-12-18/run_audit.py`
- Runtime: Python 3.13.5; NumPy 2.3.5
- 50 independent cases submitted to `ThreadPoolExecutor(max_workers=30)`
- Standalone rerun: 50 rows; 0.024445 s wall time.
- The Python environment emitted an unrelated spreadsheet-runtime warmup traceback on stderr at startup; process exit status was 0 and JSON output parsed successfully.
- Raw rows: `results.json`

## Results

| Track | Cases | Result |
|---|---:|---|
| C7 SCALE rewrite semantics | 5 | Correct composition is multiplication; proposed additive fusion failed 5/5. |
| C5 alpha-renaming | 5 | Exhaustive canonical labeling of a 4-node DAG invariant under 5/5 random renamings. Tiny-case only. |
| C6 fixed-probe collision | 5 | 5/5 functions had zero error on 1,024 fixed probes but output 1 at an unsampled witness. Finite fingerprints are not proofs. |
| A3 hidden primitive payload | 5 | A primitive claimed 0 trainable parameters while hiding 1–16 KiB of table payload. |
| B symbolic discovery | 5 | With the correct basis already supplied, least squares recovered 2x+3sin(x) to near machine precision. This is basis-conditioned regression, not discovery. |
| D cross-architecture decoder | 5 | Same hand-specified feature basis embedded exactly in 2- and 4-parameter templates. Not general network compilation. |
| B attention semantics | 5 | sigmoid(QK)*V differed from softmax(QK)*V in 5/5 trials; sigmoid gates were not normalized. |
| B out-of-grammar | 5 | Vocabulary without x² approximated x² with nonzero held-out MSE, 4.17e-5–5.14e-5. |
| B sample complexity | 5 | Noisy recovery varied by seed; 16 samples performed worse than 8 in one run. Descriptive only. |
| A3 primitive compute | 5 | Zero trainable parameters coexisted with 16 KiB–4 MiB internal FP32 state and 32,768–8,388,608 multiply-add FLOPs. |

## Interpretation
1. A fair primitive budget must count serialized implementation size, constants/table payload, FLOPs, peak state/memory, and runtime—not just trainable parameters.
2. The proposed rewrite `SCALE(a) -> SCALE(b) = SCALE(a+b)` is wrong for ordinary multiplicative scales. Composition is `SCALE(a*b)`. Addition only applies under an explicitly defined log-scale parameterization.
3. Finite fingerprints are probabilistic checks, not equivalence proofs. The adversarial bump function is identical on every fixed probe and differs at an unsampled point.
4. Alpha-renaming is necessary but not sufficient. The tiny graph test passes; scalable graph canonicalization still needs typed semantics, side-effect/cycle policy, and complexity bounds.
5. Supplying the operator dictionary does not discover it. Primitive discovery needs blind held-out operators, MDL/description-length baselines, and out-of-grammar controls.
6. sigmoid gating is not standard softmax attention.
7. Decoder success remains narrow: one known feature expression in two templates does not compile arbitrary atom graphs into MLPs, residual nets, CNNs, transformers, or multimodal models.

## Verdict
- **Supported:** SCALE rewrite correction; alpha-renaming matters; fixed finite probes can collide; parameter-only accounting is gameable; sigmoid gating is not softmax attention.
- **Not established:** automatic primitive discovery, a genuinely compact substrate, general cross-architecture weight generation, or strict H1.
- **Next high-value work:** typed graph semantics plus full cost ledger; blind primitive discovery with held-out operators; decoder tests on unseen functions against architecture-specific baselines; independent random/adversarial probes plus formal equivalence where tractable.

All evidence here is synthetic toy evidence. Do not extrapolate it to pretrained LLMs or real multimodal checkpoints.
