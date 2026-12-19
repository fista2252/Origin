# SFS-001 result — shared function substrate expressivity pilot

**Status: POS for the narrow expressivity gate only. H2 remains open.**
**Execution:** isolated CPU Python runtime, Python 3.13.5, NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0.
**Dataset:** bundled public scikit-learn `load_digits` (1,797 labeled 8×8 images). No download or private data.
**Seed recorded:** 20261218 (the deterministic task set itself is exhaustive).

## Frozen question and method

Can one unchanged typed primitive vocabulary express scalar addition and image rotation through separate graphs, each with at most 10 operation nodes?

The vocabulary contained seven generic operations: ADD, SUB, MUL, SIN, COS, AFFINE2D and BILINEAR_SAMPLE. The addition graph had one node. The rotation graph had four nodes: COS → SIN → AFFINE2D → BILINEAR_SAMPLE. Both graphs were hand-authored; no discovery or learning occurred.

## Results

| Task | Cases | Result | Gate |
|---|---:|---:|---|
| Addition over all ordered pairs 0..9 | 100 | 100/100 exact; 100% | PASS |
| Image rotation, 15° | 1,797 | RMSE 1.3432692280e-16 | PASS |
| Image rotation, 30° | 1,797 | RMSE 1.7641264943e-16 | PASS |
| Image rotation, 45° | 1,797 | RMSE 1.8318582060e-16 | PASS |
| Rotation aggregate | 5,391 | RMSE 1.6605439865e-16; max abs error 1.7763568394e-15 | PASS (<=1e-6) |

The rotation reference was `scipy.ndimage.rotate` with order=1, reshape=False, constant-zero boundary semantics. Dataset image and label hashes are in `results.json`.

Both ablation controls passed: removing ADD rejects the addition graph; removing BILINEAR_SAMPLE rejects the rotation graph. Both graphs use the same primitive implementations and are below the 10-node limit. Three CPU smoke tests passed.

## Debugging disclosure

An initial exploratory implementation used the wrong rotation-axis convention and partial edge interpolation. It produced RMSE 0.3584032847 and max absolute error 1.0 against SciPy. Inspection of SciPy's documented sorted-axis convention and constant-boundary semantics identified the implementation mismatch. The corrected implementation then produced the values above. This was an implementation correction, not a change to the task set or scoring threshold; nevertheless, the initial failed diagnostic is preserved here and the result should be treated as an expressivity implementation pilot, not a blinded confirmatory benchmark.

## What this proves

Only this narrow statement: a single fixed library of generic typed operations can be composed into two small hand-authored programs that reproduce addition and the selected image-rotation implementation.

## What this does not prove

- Atoms are more fundamental than numerical weights.
- Atoms can be discovered automatically from data.
- A learned vocabulary transfers across tasks or modalities.
- A function graph reconstructs a trained neural network.
- The compiler can generate neural-network weights.
- Any advantage over ordinary programming, DSLs, or program synthesis.
- Strict H1 weight-only synthesis, adaptation, pruning, or distillation.

The rotation graph is effectively a compact implementation of a standard affine image transform. This is exactly why the next experiment must test automatic discovery and strong program-synthesis baselines.

## Next discriminating experiment: SFS-002

Infer reusable primitive definitions and task graphs from input/output traces for multiple held-out tasks, without supplying task-specific operation labels or hand-authored graphs. Compare against a typed DSL/program-synthesis baseline, symbolic regression and task-specific programs under matched search and description-length budgets. Hold out entire task families. Count all numeric constants and compiler code. If SFS-002 only rediscovers the same obvious primitives with no advantage over a generic DSL, ORIGIN should describe this as compositional program synthesis rather than a new substrate.
# SFS-001 implementation diagnostics

The first exploratory rotation implementation used an unsorted-axis interpretation and allowed partial bilinear contributions for coordinates outside the image. Against the frozen SciPy reference it returned RMSE 0.35840328471029065 and max absolute error 1.0.

The mismatch was traced to the reference implementation's axis sorting and `mode="constant"` boundary behavior. The final code uses the same output-to-input coordinate convention and returns cval for coordinates outside the image domain. Final aggregate RMSE was 1.6605439865389892e-16 and maximum absolute error 1.7763568394002505e-15.

This diagnostic is retained to make the implementation repair visible. It is not silently discarded and does not count as a separate method condition.
