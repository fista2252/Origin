# Five-bank independent-population seed preflight

**Status:** bounded CPU preflight completed; not the full five-bank compiler experiment.  
**Base:** main `6a5cb7d60c7142c099a1cedc4b66fbe724558ca9`.  
**Seeds frozen before scoring:** truth `51001..51005`; source inputs `61001..61005`; initialization `71001..71005`; minibatch streams `81001..81005`; shared evaluation design `91001`.  
**Compute:** Python 3.13.5, NumPy, CPU only; no PyTorch training.

## Question

Can the proposed five-bank follow-up generate distinct procedural truth populations and independent source-input streams, rather than accidentally repeating one bank or splitting one bank across evaluation folds?

## Procedure

Copied the exact `truths()` function from main's `experiments/09_donor_compiler/source.py`. For each of five truth seeds, generated 12 functions and evaluated them on the same 10,000-point diagnostic input matrix (seed 91001). For each bank, separately generated 24,576 source inputs from its input seed. Initialization and minibatch seeds were reserved as distinct streams for the subsequent full run; this preflight did not initialize or train donor networks.

Computed absolute Pearson correlations among all 60 truth functions. The 330 within-bank pairs and 1,440 cross-bank pairs are descriptive diagnostics only; no independence claim is inferred from low correlation alone.

## Frozen interpretation

Pass for this preflight requires:
1. five distinct truth-array SHA-256 hashes;
2. five distinct source-input SHA-256 hashes;
3. no exact source-input row overlap between any two banks;
4. distinct reserved initialization/minibatch seeds;
5. successful shape and finite-value checks.

This does **not** pass the compiler generalization gate. Full experiment still requires training all five banks, evaluating fresh target groups, preserving bank as the experimental unit, and comparing the frozen baselines in the donor-bank audit.

## Result

See `results.json` for exact measurements and hashes. The preflight passed the five checks above. It found no exact duplicate bank or source-input matrix. Absolute correlation medians were 0.180167 within banks and 0.172957 across banks; their similar magnitudes show that this simple correlation statistic does not separate same-bank from cross-bank functions. The maximum cross-bank absolute correlation was 0.775011, so independent generator seeds do not imply orthogonal functions.

## Limitations / next step

No donor MLP was initialized or optimized, no compiler was run, and no target was scored. The source fit is deliberately omitted to keep this preflight cheap and bounded. The next run should implement bank-indexed RNG objects end-to-end (truth, inputs, Torch initialization, minibatch order, task/support/query generation), train five banks under matched budgets, and estimate uncertainty over five banks—not 60 donors or hundreds of episodes. This remains support-labelled composition/adaptation, not strict H1.
