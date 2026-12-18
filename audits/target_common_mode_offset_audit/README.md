# Experiment 09 target-offset audit

**Scope:** static source audit only; no benchmark rerun or new model score.

## Finding

In `experiments/09_donor_compiler/benchmark.py`, `episodes()` constructs each target as:

```python
y = ...  # pair / triple / link function
yield {"y": y + rng.uniform(-0.35, 0.35), ...}
```

The `uniform` call has no `size` argument. NumPy therefore returns one scalar, which is broadcast across all 1,088 support and query targets for that episode. It is a **single common-mode offset**, not independent observation noise.

## Consequence

This does not invalidate the stated noiseless function-composition result: a common offset is part of the target function and is learnable as an intercept from support labels. It does mean the benchmark must not be described as testing robustness to noisy labels. It also makes the support/query target residuals unusually clean: there is no per-example measurement noise.

The existing results remain exactly as scored. Do not retroactively alter the frozen benchmark or recompute its scores under a different target process.

## Recommended follow-up (new protocol, not a correction)

If noisy-observation robustness matters, register a separate stress protocol before scoring:
- preserve the current clean/common-offset condition unchanged;
- add iid zero-mean noise with an explicit `size=len(x)` draw, using predeclared noise scales relative to training-target standard deviation;
- draw noise independently for support and query, and report latent-function NMSE separately from noisy-observation prediction error;
- keep task/group/bank splits unchanged and pair every method on identical noise draws;
- freeze seeds and acceptance criteria before execution.

This is few-shot adaptation/composition because the compiler receives support labels. It is neither strict H1 weight-only synthesis, pruning, nor distillation.

## Reproduction

Run the static audit with Python 3.10+:

```bash
python audits/target_common_mode_offset_audit/audit.py experiments/09_donor_compiler/benchmark.py
python -m unittest audits/target_common_mode_offset_audit/test_audit.py
```

The script reports the scalar broadcast site; tests verify the AST pattern. These commands were **not run in the hosted session**, which had GitHub connector access but no repository checkout/runtime.
