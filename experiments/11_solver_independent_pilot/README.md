# ORIGIN-Solver — independent-population nonlinear compiler pilot

> **Review branch, not merged.** See [REVIEW_STATUS.md](REVIEW_STATUS.md) for the transfer inventory and missing artifacts. The original report below describes the local experiment bundle.

**15 December 2026.** Exploratory CPU-scale research, not the repository's experiment 10 confirmation. Parent project: https://github.com/fista2252/Origin. The mathematical source distribution and prior multilinear rule are based on experiment 09 (source and protocol inspected at the current repository snapshot). No new repository commit was made.

## Question and result

Can a compiler choose a sparse group of frozen, previously trained neural networks, then select a suitable small interaction head from target support labels, without updating donor weights? The previous multilinear grammar performed well on polynomial tasks but poorly on saturating links. This pilot adds two nonlinear single-index heads and selects the head using support-only cross-validation. It also tests new source populations rather than relying on one shared bank.

All locally frozen pilot acceptance criteria passed: 24/24 saturation tasks passed at both budgets (threshold NMSE < 0.05); combined pair/triple median degradation was 0 at 32 labels and 0.000304 at 64, below the 0.001 maximum; trained adaptive banks beat matched random and unrelated adaptive banks on each of three bank medians. This is evidence for restricted compositional learning, not for universal weight generation. Nonlinear fitting is much more expensive than the original head, and no lifecycle speed advantage is established.

## Setup

72 source networks trained (36 relevant, 36 unrelated); 36 matched frozen initializations. Three independently generated populations, 12 donors per relevant/control bank. Each donor 8→64→64→64→1 GELU, 8,961 trainable parameters. Independent probe median NMSE: 0.00746, 0.00889, 0.00780 for the three relevant banks. Source training uses 8,192 input observations and 500 Adam minibatches; target query tasks are constructed from the analytical source functions, not the learned outputs. Four composition conditions in one synthetic regression domain, 24 target episodes each, nested 32 and 64 label budgets, 1,024 independent query inputs per episode. The compiler does not receive target function type, true group identities, analytic simulator or query labels. Nine compared arms yield 1,728 primary rows; privileged post hoc true-group diagnostics add 384 rows.

## Main result (median NMSE, lower is better; passes below .05)

| Family | Labels | Original polynomial | Adaptive | Original passes | Adaptive passes |
|---|---:|---:|---:|---:|---:|
| Pair | 32 | .01768 | .01768 | 23/24 | 23/24 |
| Pair | 64 | .01630 | .01630 | 24/24 | 23/24 |
| Triple | 32 | .02542 | .02542 | 23/24 | 23/24 |
| Triple | 64 | .02223 | .02223 | 23/24 | 23/24 |
| Saturating | 32 | .08756 | .01398 | 3/24 | 24/24 |
| Saturating | 64 | .07224 | .01224 | 7/24 | 24/24 |
| Asymmetric | 32 | .12464 | .02336 | 1/24 | 21/24 |
| Asymmetric | 64 | .08818 | .01743 | 1/24 | 24/24 |

Pass counts: 185/192 adaptive versus 105/192 polynomial. Both nested budgets count as separate budget-specific measurements, not independent tasks. The adaptive method improves all 48 saturation cases and 46/48 asymmetric cases strictly. It is not uniformly superior: one pair trial at 64 labels became a failure. The adaptive method chose polynomial in 95/96 polynomial-family cases; it chose tanh or bent in all saturation cases and 46/48 asymmetric cases. At 32 labels the fixed bent head passed 22/24 asymmetric cases vs adaptive 21/24, so the gate is not optimal.

Matched controls (median across all four conditions in each independent bank; see decision.json): at 64 labels the trained adaptive errors are .01666/.01525/.01683, random .90147/.84865/.82261, unrelated .91532/.91797/.86714, raw RBF .50171/.44237/.47532. All random, unrelated, raw RBF controls had zero passes at the absolute threshold across both budgets. These are conditional on the synthetic task construction and the matched search spaces. No trained target MLP baseline was run in this pilot; the original benchmark included one, but the two experiments are not interchangeable.

## Diagnostic and theory

Supplying the true donor identities (a privileged exploratory diagnostic on the same episodes) and using the tanh head yields 24/24 saturation passes at each budget; exact-source true-group tanh has effectively zero error. Known-group bent yields 23/24 and 24/24 asymmetric passes on trained responses and 24/24 at both budgets on exact responses. The primary adaptive exact-source arm also gives near-zero saturation error. These diagnose head mismatch and approximation/selection error, but they cannot count as deployable successes.

Restricted exact-recovery proposition: with an available, known feature map phi made of donor outputs and their products, if the true target is y(x)=phi(x)^T beta and the noiseless support design Phi has full column rank, then beta=(Phi^T Phi)^(-1) Phi^T y exactly recovers the coefficients and matches the target for all x. For an imperfect available map A and errors y=A beta+e, ordinary least squares gives beta_hat=beta+A^+ e; query error is bounded by the query feature norm times ||A^+|| ||e|| plus the local approximation error. This proposition assumes a correct known grammar/group, sufficient rank, noiseless or bounded-error data, and unregularized least squares. It is not a theorem about the adaptive selector, ridge bias, or arbitrary neural models. It shows why reusable computations and the right interface can avoid full retraining in a limited class.

## Cost and reload

Median head fit 18.97 ms polynomial vs 352.60 ms adaptive across all cases, about 18.6x slower. These elapsed times were measured amid concurrent CPU processes; donor response evaluation and export are excluded, and RBF fit includes query prediction. Source prep/training (both banks) recorded 6.32, 10.30 and 8.01 s on CPU. No matched lifecycle comparison or V1 cost gate. Three preselected standalone saturation exports (64 labels; one from each bank) have 26,898–26,899 stored numeric values, including normalization buffers; cold process replay on 1,024 probes each matched original predictions within 1.14e-6 maximum absolute error. No donor bank required for inference. These are much smaller than the project's 100k–1m V1 band.

## Reproduce

Install requirements in a clean environment. Python, PyTorch 2.10.0+cpu, NumPy 2.3.5, SciPy 1.17.0 used here. Run `python -m unittest -v` (four passed). `python replay.py` validates the three included models against their saved predictions. `python run.py` reruns the primary protocol sequentially. To reproduce the recorded chunked workflow (requires fresh output directory to preserve released measurements):

```sh
for seed in 31003 32003 33003; do
  for start in 0 8 16 24; do
    python run_chunked.py "$seed" "$start" "$((start+8))"
  done
done
python summarize.py
python diagnostic.py
python replay.py
```

`diagnostic.py` needs the locally generated bank caches from the chunked run. The bundle excludes the caches. Raw primary rows in results.csv, complete grouped summary in summary.csv, paired gate results in decision.json, privileged rows in diagnostic.csv, source metrics in sources.json, standalone model checksums in exports.json. PROTOCOL.md and FREEZE.sha256 preserve the pre-score plan and source hashes. NOTES.md records execution limits and scope. The local freeze is not an independently timestamped public preregistration.

## Next decision

Keep the adaptive head as a candidate, not as the default yet. Confirm on the existing frozen experiment-10 protocol with the 103k bank and on a newly fitted full-scale bank. Use matched conventional baselines, add genuinely different task domains, improve head screening/cross-validation cost, and test outside the supplied nonlinear grammar. The four families here are related synthetic compositions and count as one domain, not four V1 breadth families. No paid compute or GitHub upload. No novel universal algorithm is established.
