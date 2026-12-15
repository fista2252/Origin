# ORIGIN-Composer — exploratory additive composition pilot

## Reproduce
Python with NumPy and PyTorch (CPU sufficient). No paid compute or network calls in experiment.

```sh
python -m pip install numpy torch
python -m unittest -v
python run.py
```

The script writes `results.json` (all 200 method/seed/task observations, seed means, elapsed runtime), and `example_generated_weights.npz` (actual executable generated weights for seed 0, task 0, all methods). `run.log` and `green.log` capture this execution. `red.log` captures the expected initial failing test before implementation. Run from this directory. Windows supported; CPU is sufficient, GPU is not used. The local user's physical hardware was not benchmarked.

## Protocol
Five seeds; each seed independently trains four one-dimensional primitive ReLU MLPs (sin(pi*x), x^2, cos(pi*x), x^3) and twelve MLPs for two-term linear combinations, using Adam for 1,000 steps and 256 independently drawn inputs per network. 32 hidden units; 97 parameters each. The generator receives only trained source weights and explicit 4-dimensional coefficient descriptions. Each seed has five held-out tasks with 3 or 4 nonzero coefficients; none are present in source training. Test inputs are a dense uniform grid of 2,001 points in [-1,1]. Conventional reference networks are separately trained on those tasks and never used by the generator. Each reference is 32 units. Five seeds, same five test task definitions (not 25 independent task families). This protocol is exploratory, not preregistered externally.

The mixer uses the exact L2 inner product between scalar-input piecewise-linear ReLU functions over [-1,1], calculated using their breakpoints derived from weights and their values at those breakpoints. It solves a ridge-stabilized Gram projection onto a dictionary, then least-squares regression from task coefficient vectors to dictionary coefficients. A new network is assembled by concatenating hidden units and scaling output weights. No original training examples or task targets are consumed by the mixer, and no target-model gradient training occurs. This is nonetheless a form of analytically derived functional information, not a strictly raw-tensor-statistics method. It is not a neural generative foundation model. The task description explicitly exposes the primitives and the allowed linear operation. The experiment cannot establish autonomous primitive discovery, nonlinear composition, cross-modal transfer, or novelty.

## Results (mean NMSE across five seeds and five tasks)

| Method | NMSE | Width |
|---|---:|---:|
| All 12 pair networks, learned linear mix | 0.000471585 | 384 |
| Conventional target training | 0.000881545 | 32 |
| Learned primitive composer | 0.001070273 | 128 |
| Manual primitive composition | 0.001107548 | 128 |
| Learned 4-pair dictionary | 0.001710992 | 128 |
| Shuffled primitive output weights | 0.185241808 | 128 |
| Random dictionary | 0.240904534 | 128 |
| Nearest pair network | 0.294257934 | 32 |

Four automated tests passed. Measured experiment runtime 5.733 seconds on CPU (excludes Python imports). Results favor trained rather than random/shuffled dictionary contents in this deliberately favorable task family. No superiority to simple linear composition is established. The all-pair baseline has three times the hidden width of the primitive composer; conventional reference has one-quarter. Compute and output capacity are not matched across all baselines; the four dictionary methods match width. Shuffled and random dictionaries are not matched for functional span/conditioning. Do not compare numerical NMSE directly against earlier ORIGIN benchmark, which used different tasks and networks. The stronger all-pair baseline is also the same linear mixer, but with more basis functions. It is not a fundamentally different algorithm. The apparent difference from manual composition is small and not tested for significance. The experiment uses hand-specified related primitives and explicit linear coefficients: this is expected to work by mathematical closure under addition.

## Next experiment
Hold out nonlinear compositions, including products and nested functions; compare fixed symbolic composition, analytic compilation, learned routing/mixing and retrieval. Use matched parameter budgets and independent held-out task families; audit domain shifts and source/target leakage. No paid cloud compute warranted from this pilot.


**Archive note:** Any mentioned generated checkpoints, binary arrays or execution logs are outputs of the historical scripts and are not included. Regenerate as necessary using the source code.
