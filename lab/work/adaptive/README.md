# ORIGIN adaptive scalar links

On the frozen confirmation, the adaptive compiler passed all 72 episodes with 5% support noise, all 24 variable-frequency sine episodes, and all 24 mixed-wave episodes. The original compiler passed 50, 2, and 0 in those conditions. Clean pass counts were identical at both support sizes.

| Condition | Original pass count | Original mean / median NMSE | Adaptive pass count | Adaptive mean / median NMSE |
| --- | ---: | ---: | ---: | ---: |
| 32 clean labels | 72/72 | 0.000205 / 0.000219 | 72/72 | 0.000204 / 0.000219 |
| 8 clean labels | 71/72 | 0.000606 / 0.000360 | 71/72 | 0.000570 / 0.000351 |
| 32 labels with 5% noise | 50/72 | 0.028212 / 0.000636 | 72/72 | 0.000446 / 0.000423 |
| 32 labels, sine | 2/24 | 0.962932 / 1.132654 | 24/24 | 0.001221 / 0.000687 |
| 32 labels, mixed wave | 0/24 | 1.078772 / 1.167697 | 24/24 | 0.001840 / 0.001352 |

Pass means NMSE ≤ 0.01 on 1,024 clean query labels, normalized by the episode's query target variance. Among the 24 noisy tanh episodes, the adaptive compiler passed 24 with mean NMSE 0.000399. The original compiler passed two with mean NMSE 0.083670. Both passed all noisy sums and products. The adaptive compiler's sole eight-label failure was a product with NMSE 0.0145, even though it selected the correct donor pair and operation. The adaptive compiler selected Fourier for all 24 mixed waves and 23 of the sine episodes. It selected tanh for the remaining sine episode, which passed.

| Condition | Original build / inference, ms | Adaptive build / inference, ms |
| --- | ---: | ---: |
| 32 clean labels | 0.974 / 1.469 | 1.821 / 1.604 |
| 8 clean labels | 0.732 / 1.526 | 1.478 / 1.682 |
| 32 labels with 5% noise | 0.902 / 1.398 | 1.846 / 1.586 |
| 32 labels, sine | 1.323 / 1.400 | 20.335 / 1.746 |
| 32 labels, mixed wave | 0.925 / 1.411 | 20.561 / 1.671 |

These are per-episode medians on CPU with two numerical threads configured. Construction includes support feature evaluation, selection and in-memory payload construction. Inference includes selected donor and head evaluation on 1,024 inputs. The one-time shared donor fit took 32.6 ms from 165,888 upstream scalar observations. Timing excludes disk serialization and process startup.

## Compiler and scope

The compiler checks affine, product, and tanh heads across all 28 donor pairs and ranks fits with a Bayesian information criterion. Tanh initializes from a weighted, clipped inverse and refines on the original observation residuals in output space. Labels outside the tanh range remain eligible and take part in the output-space fit.

When the initial models leave substantial residual error and at least 16 labels are available, the compiler searches for a two-donor scalar projection plus a Fourier link. It screens projection directions with a frequency grid and then learns a continuous projection and free sine and cosine coefficients by damped least squares. One and two harmonics are available, with five and seven head coefficients including the projection and intercept. The final artifact stores the selected donor coefficients and head.

The original sine cases were used for development. Before confirmation, the solver, runtime, benchmark and evaluation harness were hashed. The three confirmation seeds used the same previously reserved pairs and new episodes. For the additional waveform, the generator independently sampled frequency, phase and harmonic amplitude. The mixed wave lies within the supplied two-harmonic Fourier family. Results cover two periodic families outside the original compiler's grammar. They leave eight-label Fourier inference, noisy periodic support, and generalization to links outside the supplied families open. The solvers received support inputs and labels, the upstream donor bank, and query inputs. The harness hashed the prediction stream before scoring it against the held-out query labels and task metadata.

## Reproduce

Use NumPy with the original sibling `work/compiler` folder present.

```powershell
python work/adaptive/evaluate.py
python work/adaptive/evaluate.py --development
```

The standalone example in `standalone/` contains a 4,170-byte NPZ with 615 stored learned coefficients and replay inputs, targets and outputs. Its mixed-wave NMSE was 0.002335. Run `python -B demo.py` from the archive root to check the replay. The runtime is `adaptive_model.py` in this directory.

[Protocol](protocol.md) · [Frozen source hashes](frozen.json) · [Confirmation per-episode metrics](rows.csv) · [Confirmation summary](summary.json) · [Development summary](development_summary.json)
