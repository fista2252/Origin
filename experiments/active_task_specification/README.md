# ORIGIN: active task specification

Can a few carefully chosen answers identify a reusable computation more cheaply than passively collecting labels? This is a separate hypothesis from transferring weights or matching representations as in experiments 43–44. It probes the **target task**, not a checkpoint, donor network, or its training process. It deliberately relaxes the zero-target-information requirement. This is an ORIGIN pilot applying established [membership queries](https://doi.org/10.1007/BF00116828) and [greedy active learning](https://proceedings.neurips.cc/paper/2004/hash/c61fbef63df5ff317aecdc3670094472-Abstract.html), not a novel active-learning algorithm.

## Reproduce

```sh
python -m pip install numpy
python experiments/active_task_specification/run.py > results.json
```

Laptop-scale: around 1.1 s on the test cloud CPU, with BLAS single-threaded, no GPU. A second run matched all 4,608 measurement rows exactly except timing. Rows share trials and predictions and are not independent replications.

## Protocol

A library of 112 single-neuron classifiers represents majority over three of eight Boolean features and its complement. For 96 seeded trials, draw the target independently of a random split into 128 available query inputs and 128 never-queried evaluation inputs. Contrast adaptive posterior bisection, fixed greedy pair separation (designed without labels), random membership queries, and ridge trained on the same random labels. Compare budgets of 4, 8 and 16 bits of target-specific feedback, with 0% and 10% independent response corruption. All policies see the same corrupted answer if they ask the same question. Selection only sees allowed query inputs, the declared library, and answers acquired so far. The selected classifier is the explicit integer pair `(w,b)` with prediction `int(w @ x + b > 0)`; no gradient training is used. Out-of-library targets are XORs of majority functions over disjoint triples; none is representable by any compiled candidate.

## What happened

| Target | Label noise | Answers | Adaptive | Fixed greedy | Random queries | Random-label ridge |
|---|---:|---:|---:|---:|---:|---:|
| In-library | 0% | 8 | 100.0% | 98.5% | 84.6% | 75.4% |
| In-library | 10% | 8 | 81.0% | 80.0% | 76.4% | 67.5% |
| In-library | 10% | 16 | 98.3% | 89.4% | 90.8% | 77.7% |
| Outside library | 0% | 16 | 47.4% | 47.9% | 48.3% | 48.6% |
| Outside library | 10% | 16 | 47.7% | 48.5% | 48.3% | 48.9% |

Adaptive exactly recovered 96/96 noiseless in-library rules at eight answers, versus 92/96 for the strong fixed design. At 16 answers and 10% noise, it recovered 91/96 exactly, versus 60/96 fixed and 65/96 random. At four noiseless answers random was better than adaptive (69.6% vs 64.7%). The most important result is the failure: on unseen XOR tasks, adaptive accuracy was 47.4% at 16 clean answers despite mean posterior confidence of 85.0%. The posterior is conditional on a wrong library and cannot be used as a correctness guarantee. Ridge is a simple baseline, not a comprehensive one. Query ordering CPU time was sub-millisecond after building the library; the fixed reusable design cost around 7.3 ms per split. No human effort, library-construction cost, or real-task wall-clock comparison was measured.

## Handoff

- **Supported in this toy pool:** adaptive questions can reduce ambiguity and rescue exact recovery under noise when the target lies within the library.
- **Not supported:** general weight generation, out-of-library generalization, or lower total cost on real tasks. No claim of statistical significance or novelty.
- **Next decision:** test whether an independent, budgeted audit can catch library mismatch before adding any richer compiler. Compare a held-out rejection gate against posterior-only and repeated query baselines at the same total answer budget; report accepted error, coverage and in-library false rejects. Freeze the gate before evaluating new rule families, and do not treat abstention as successful model construction.
