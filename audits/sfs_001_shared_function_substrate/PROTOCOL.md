# SFS-001 — Shared Function Substrate: expressivity pilot

**Status:** protocol frozen before scoring; CPU-only bounded pilot.
**Track:** H2 / shared computational representation. This is not strict H1, weight-only synthesis, adaptation, pruning, or distillation.
**Base:** main at `9c0459bdefdd0563f29785a4c84bae8f4fa271f8`.
**Branch:** `research/sfs-001-shared-function-substrate`.
**Freeze date:** 2026-12-18.

## Question

Can one fixed, typed vocabulary of generic computational primitives express two different functions—scalar addition and image rotation—using separate small composition graphs, without adding task-specific primitive definitions?

This tests only expressivity of a hand-designed substrate. It does not test automatic atom discovery, learned reuse, neural-network reconstruction, universal representation, or a construction advantage.

## Data and scope

- Public benchmark: scikit-learn `load_digits` (1797 labeled 8x8 handwritten digit images; bundled public dataset).
- Arithmetic operands: all ordered pairs of digit labels 0..9 (100 cases); held-out is the full Cartesian product, not a learned split.
- Image task: rotate all 1797 images at 15°, 30°, and 45° with output shape fixed at 8x8.
- No external downloads, private samples, model checkpoints, target training, or paid compute.
- Deterministic execution; NumPy/SciPy/scikit-learn versions recorded in results.

## Frozen substrate

One shared typed primitive library supplies:
1. scalar add, subtract, multiply;
2. sine and cosine;
3. 2-D affine coordinate transform;
4. bilinear image sampling with zero padding;
5. typed constants, tuple construction, and composition.

Each task is represented as a graph composed only from these library primitives. Task graphs may select parameter values (e.g. requested rotation angle) but may not define new operations. The library is deliberately generic; the two graphs are authored by hand in this pilot.

## Conditions and controls

- **Shared-substrate graph:** addition graph and rotation graph use the same primitive implementation library.
- **Direct reference:** Python scalar addition and `scipy.ndimage.rotate(order=1, reshape=False, mode='constant', cval=0, prefilter=False)`.
- **Ablation controls:** remove scalar-add primitive (addition graph must fail type checking); remove affine-coordinate or bilinear-sampling primitive (rotation graph must fail type checking).
- **Random control:** fixed-seed random typed graph generation; must not match either task's required output contract. This is a negative control, not a performance baseline.
- **Complexity accounting:** report primitive calls and graph nodes; no claim that node count is a fair comparison to a neural network's parameter count.

## Frozen scoring and gates

1. Addition: exact equality on all 100 ordered pairs; required accuracy = 100%.
2. Rotation: compare each graph output with the SciPy reference over all 1797 images × 3 angles. Report max absolute error, RMSE, and normalized RMSE (reference range denominator). Required RMSE <= 1e-6 to count as implementation-equivalent; otherwise report failure and exact error.
3. Both ablations must reject the graph before scoring; if they do not, the type-system control fails.
4. Both task graphs must use the same unchanged primitive library and each have <= 10 operation nodes.
5. Report all results, including failures. No tuning after seeing scores. No statistical significance claim: this is a deterministic expressivity/implementation test.

## Interpretation boundary

A pass demonstrates only that a hand-authored compositional program over shared generic operations can express these two tasks. It does not show that atoms are more fundamental than weights, that atoms can be learned/discovered, that the same learned parameters transfer across tasks, or that neural networks can be reconstructed/compiled from such graphs. Those require SFS-002 onward.

## Reproduction

```bash
python -m pip install numpy scipy scikit-learn
python audits/sfs_001_shared_function_substrate/run.py
```
