# Cross-family atom transfer stress test (2026-12-19)

Status: completed exploratory benchmark; not proof of general weight generation.

## Protocol
- 6 synthetic target families: softplus, erf, sinc, atan, logsumexp, smooth_abs.
- 10 seeds/parameter variants per family: 60 cases.
- 3 methods per case: full generic feature dictionary, source-selected 16-atom transfer, modest MLP reference: 180 rows.
- 20 worker processes; 3.05 seconds wall time.
- Each method receives 192 target observations; 64 held-out in-domain points. Extrapolation is evaluated on 2,048 points in [-1.5,1.5]^2.
- Transfer selection excludes the target family and uses 480 source observations from the other five families. Top 16 atoms selected by normalized source-family correlation.
- Hand-designed candidate bank: low-degree polynomials, sinusoidal, RBF, rational, abs, ReLU, tanh. Target primitive implementations are not directly called by the bank.

## Results
NMSE lower is better. GREEN count requires both test and extrapolation NMSE <= 0.01.

| Family | Method | Median test | Worst test | Median extrap | Worst extrap | GREEN / 10 |
|---|---|---:|---:|---:|---:|---:|
| softplus | Full dictionary | 1.14e-9 | 4.45e-8 | 4.39e-5 | 1.07e-4 | 10 |
| softplus | Transfer | 0.0436 | 0.0931 | 0.2799 | 0.7931 | 0 |
| softplus | MLP | 0.1189 | 0.2139 | 0.2398 | 0.3934 | 0 |
| erf | Full dictionary | 6.04e-8 | 2.42e-6 | 5.60e-4 | 0.0841 | 8 |
| erf | Transfer | 5.89e-4 | 0.00292 | 0.0169 | 0.2814 | 1 |
| erf | MLP | 0.0327 | 0.0843 | 0.0910 | 0.1614 | 0 |
| sinc | Full dictionary | 1.99e-7 | 1.22e-6 | 0.00397 | 0.0465 | 6 |
| sinc | Transfer | 0.0754 | 0.1672 | 1.7558 | 5.7509 | 0 |
| sinc | MLP | 0.8408 | 1.1024 | 1.0425 | 2.0504 | 0 |
| atan | Full dictionary | 7.30e-7 | 2.86e-4 | 0.00640 | 0.1347 | 6 |
| atan | Transfer | 4.60e-4 | 0.00459 | 0.0535 | 0.1972 | 2 |
| atan | MLP | 0.0282 | 0.0651 | 0.0892 | 0.2046 | 0 |
| logsumexp | Full dictionary | 1.64e-9 | 1.73e-8 | 3.30e-5 | 7.85e-5 | 10 |
| logsumexp | Transfer | 0.00410 | 0.0534 | 0.0888 | 0.3828 | 2 |
| logsumexp | MLP | 0.1077 | 0.1598 | 0.1982 | 0.3629 | 0 |
| smooth_abs | Full dictionary | 4.83e-6 | 2.76e-5 | 0.1396 | 0.2072 | 2 |
| smooth_abs | Transfer | 0.00138 | 0.00691 | 0.1077 | 0.1656 | 2 |
| smooth_abs | MLP | 0.0712 | 0.1102 | 0.3411 | 0.6646 | 0 |

## Readout
- The tested transfer method failed its robustness goal: only 7/60 target cases were GREEN.
- Full dictionary achieved 42/60 GREEN, but it is a large hand-designed bank fitted on target observations—not a discovered universal substrate.
- MLP achieved 0/60 GREEN and is only a modest 32x32 tanh reference, not a tuned state-of-the-art baseline.
- Transfer had a larger data budget: 480 source + 192 target observations per case, versus 192 target observations for the other methods. Despite that extra source information, it usually lost.
- Sinc was the clearest transfer failure, especially under extrapolation.

## Limits
Synthetic analytic tasks only; hand-designed candidate bank; source and target share input/output conventions; no adaptive query policy; no FLOP or peak-memory accounting. This does not discover primitives, synthesize neural weights, prove strict H1, or show that transfer is impossible.

## Next test
Compare source-selected 16 atoms against a random 16-atom control, no-transfer baseline, full dictionary, and equal-total-query-budget transfer. Require executable composable operators with explicit contracts and held-out semantic-family evaluation.

Complete per-seed data and executable source are in the local experiment artifact bundle; the summary table above is the committed record for this branch.
