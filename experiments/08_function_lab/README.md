# ORIGIN Function Lab — exploratory mathematical experiments

## Scope
Investigate representation, function-space composition, intervention invariance and active identification. No claim of novelty or general weight generation. CPU only; NumPy and PyTorch. No paid compute. The methods use known mathematical properties of scalar-input continuous piecewise-linear ReLU networks. The extraction is exact in real arithmetic (implemented with floating-point tolerance), over a bounded interval. The canonical representation is the irredundant list of knots and values; it does not preserve internal architecture or all causal information.

## Reproduce
```
python -m pip install numpy torch
python -m unittest -v
python run.py
python extension.py
```
Five software tests passed after implementation (initial RED and GREEN logs retained). Primary run 10.32 s and exploratory extension 3.24 s of measured code execution, excluding imports. No external datasets or downloaded checkpoints. Results include individual runs, not only aggregates.

## A. Exact functional extraction and algebra
Ten pairs of independently initialized and trained 1→12→12→1 ReLU nets (193 parameters each), 650 Adam updates, 257 deterministic inputs on [-1,1]. Targets 0.8 sin(pi*x) and 0.7*x^2-0.35. Ten seeds per function. Original models' mean NMSE: 0.00111745 and 0.00095016. Evaluated on 10,001 evenly spaced inputs (same interval, not independent samples). Source weights are passed through exact piecewise-linear algebra, not used as tokens. No gradients or target training for composition. For nesting, scale the first source by its maximum absolute output if greater than 1 to remain in the second source's domain.

- Permute and positively rescale hidden units, compensate outgoing weights. Raw relative L2 distance averaged 14.41245; extracted function maximum absolute difference averaged 8.271e-16. All 10 have same knot count, max knot-location discrepancy 3.331e-16. Extraction vs original forward mean max error 1.227e-15.
- Sum: union of knots; compile using a hinge expansion. Mean maximum discrepancy vs direct source sum 2.576e-15; mean 69.7 output params (two sources combined 386).
- Sequential composition: find preimages of outer breakpoints in each inner affine segment. Mean max discrepancy vs direct source nesting 2.170e-15; mean 88.9 output params. NMSE vs underlying analytic task 0.0120113 (source errors propagate).
- Product: exact product is generally piecewise quadratic, so not exactly representable by a finite ReLU network. Start at union of source knots; add 24 subdivisions selected by maximum midpoint chord error. Compared with uniform interpolation at matched knot counts, both averaged 141.7 parameters. Relative to direct product of trained source functions, adaptive NMSE 1.6431e-5, uniform NMSE 5.5725e-5, adaptive mean max error .001070 vs uniform .004497. Against true analytic product adaptive NMSE .0024356. This is an oracle-like mathematical approximation based on the available source functions, not learned composition or evidence of novel capability discovery. No matched conventional target training or optimal spline approximation baseline.

## B. Intervention fingerprints
100 constructed random shallow ReLU networks with 8 positive-direction hinges. Split highest RMS-contribution neuron into 10 identical contributions with divided outgoing weights; same function. Raw top single-neuron ablation identifies the same original component in 0/100; grouping identical duplicated hinge contributions identifies it in 100/100. Group membership was known in the simulation (can be recovered from exact matching in this special construction). Mean maximum group RMS difference 8.44e-17. This is a deliberately adversarial counterexample to single-neuron attribution, not proof of general causal abstraction. Grouping does not solve arbitrary reparameterizations, distributed interactions, alternative decompositions, or real deep networks. The full function is not sufficient to uniquely identify its internal causal graph.

## C. Active probing
20 independent synthetic libraries, 48 triangular functions per library, each representable by 3 ReLU hinges. Candidate predictions known on 257 query locations, target identity hidden. Noiseless exact queries; no target observations accessed by policy except selected query points. Success = unique correct candidate, unresolved counted as failure. Compare adaptive max variance, static prior variance ordering, uniform grid, random. At 8 queries: 47.19%, 29.06%, 44.79%, 34.79%; at 16: 78.65%, 43.85%, 80.52%, 56.98%; at 32: 100%, 62.81%, 95.83%, 81.25%. The original active rule is not consistently better than grid. This is closed-library identification, not reconstruction of an arbitrary neural function.

Exploratory extension on 20 freshly generated libraries, 960 targets, 16-query budget: choose query minimizing expected surviving candidate count under uniform posterior (collision count of possible response partitions). Correct identification 97.40% vs variance 77.50%, grid 80.10%. On shifted/rescaled out-of-library functions (960), 708 rejected, 145 ambiguous, 107 falsely assigned a unique known candidate. No noisy queries, no real deep-net benchmark, no statistical confirmation. A unique consistent candidate does not establish equivalence outside the tested library. This is a standard active discrimination mechanism applied to toy neural functions, not a claimed invention.

## D. Exponential growth counterexample
Repeated tent map T(x)=2ReLU(x)-4ReLU(x-0.5), on [0,1]. The original width-2 deep network realizes d compositions in 6d+1 parameters; explicit spline has 2^d regions and compiles to 3*2^d+1 parameters. At d=14, 85 deep params vs 49,153 shallow compiled params; 16,384 linear segments. Verified direct deep forward against spline across all 14 depths on 10,001 sample inputs. This explains why exact flat functional representations cannot be assumed scalable even for one-dimensional inputs.

## Conclusion
Useful restricted mathematics: functionally invariant encoding, exact addition and composition, controlled multiplication approximation, group-aware attribution and information-directed probing. None proves a general computation representation or a universal generator. A compositional/hierarchical representation retaining compact reusable subfunctions rather than expanding every region is the next conceptual question. Test on known equivalences and on distinct functions with similar probes; use direct composition, symbolic simplification, conventional target training, and fixed-budget baselines. No claims that this replaces backpropagation or represents a Transformer-like breakthrough.
