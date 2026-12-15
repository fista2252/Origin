# Independent ORIGIN holdout

The compiler, learned reweighting and fixed reweighting each passed all 72 clean 32-label episodes on four held-out primitive pairs. The compiler used about a quarter of the learned method's generation time and passed 71 of 72 episodes with eight labels, versus 35 for learned reweighting. Under 5% support noise both passed 49 of 72. Every evaluated method failed on the unsupported sine composition.

| Condition | Compiler | Learned reweighting | Fixed reweighting | Uniform ridge | Learned with MLP donors |
|---|---:|---:|---:|---:|---:|
| 32 clean labels | 72/72 · 0.000216 | 72/72 · 0.000223 | 72/72 · 0.000284 | 0/72 · 0.204 | 60/72 · 0.00788 |
| 8 clean labels | 71/72 · 0.000558 | 35/72 · 0.436 | 6/72 · 0.646 | 0/72 · 0.963 | 22/72 · 0.464 |
| 32 labels with 5% noise | 49/72 · 0.0326 | 49/72 · 0.0405 | 48/72 · 0.0945 | 0/72 · 0.284 | 36/72 · 0.0472 |
| 32 clean labels, sine target | 0/24 · 1.122 | 0/24 · 1.651 | 0/24 · 2.112 | 0/24 · 1.982 | 0/24 · 1.612 |

Each cell gives the count at NMSE ≤ 0.01 and mean NMSE across episodes. We used all 1,024 clean query labels per episode and normalized by that episode's query target variance. A constant equal to the query target mean would score 1. The first four methods use the shared Legendre donor bank.

Learned reweighting beat fixed reweighting on 65 of 72 clean 32-label episodes. Its largest eight-label weakness was products, with 0 of 24 passing versus 24 of 24 for the compiler. The compiler's one eight-label miss scored 0.0110 and selected the correct donor pair with a product head for a sum target. With noise, both the compiler and learned Legendre method passed all 48 sum and product episodes. Noise took 23 of 24 tanh support sets outside the open interval (−1, 1), which disables the tanh head or link in both implementations. Those 23 all failed and the eligible tanh episode passed in both.

## Episode construction and information access

The fresh split reserves pairs (0, 4), (1, 7), (2, 6), and (3, 5) from the compositional train, validation and original test splits. Seeds 719, 811 and 947 each generate two independently drawn episodes per pair and operation. The eight primitive identities are shared across splits and their sampled outputs are available upstream. The evaluation tests novel pairings within a familiar operation family. The 8-label condition uses the first eight labels of each original episode. The noise condition uses the same original 32 inputs and adds seeded Gaussian noise independently per label, with standard deviation 5% of the clean support target standard deviation. All three conditions share the same clean query inputs and targets within each episode. Model comparisons and stress comparisons are paired.

The 24 sine cases reuse the sum episodes' donor pairs, coefficients and input samples. The target is sine of 1.75 times the original affine combination of the two standardized donor values. This keeps the donor and input distributions fixed while replacing the outer function with one that can turn nonmonotone over the operating range. The frozen compiler offers sum, product and tanh. The frozen learned method uses degree-two donor features and an identity or tanh link. The substituted sine targets test extrapolation beyond these supplied composition rules.

The verification harness generates the benchmark labels in one local process. Its prediction loop receives only the episode index, support inputs and labels, and query inputs. It receives no query targets, pair, coefficients or operation metadata. The scorer accesses the private targets and scoring metadata after the full prediction stream is computed and hashed. Checkpoint, source and prediction hashes are in [summary.json](summary.json). The original validation checkpoint is loaded without training or tuning. Its gate trained on upstream train episodes from seeds 13, 31, 53, 79, 91, 127, 151 and 181. All fresh pairs are disjoint from the upstream train pairs. No split integrity claim extends beyond the available benchmark and source history.

## Bank parity and timing

The bank fit sampled 20,736 input sites from the eight primitives, for 165,888 scalar donor observations. It produced 6,128 coefficients for 766 Legendre basis terms, including 4,193 zero coefficients. The compiler and polynomial checkpoint use identical exponent arrays and equal coefficients after casting the compiler's bank to the checkpoint's float32 precision. The largest coefficient difference before rounding was 2.81 × 10⁻⁸. The audit's shared donor fit took 0.034 seconds on CPU. The historical polynomial gate fit used 1,152 upstream episodes and optimized on 92,160 support and query labels in 21.73 seconds. The fixed and uniform baselines use gate code paths without learned parameters and share the same support-fold link selection. The MLP secondary run has its own 5,000-weight donor, which took 6.56 seconds with 128,000 upstream donor labels, plus 16.93 seconds for its gate. The historical gate timings are GPU wall times.

| 32 clean labels | Median generation | Median inference on 1,024 inputs |
|---|---:|---:|
| Compiler | 1.25 ms | 1.21 ms |
| Learned reweighting | 5.28 ms | 9.77 ms |
| Fixed reweighting | 4.35 ms | 9.60 ms |
| Uniform ridge | 2.39 ms | 10.46 ms |
| Learned with MLP donors | 4.42 ms | 0.74 ms |

Timing used one CPU thread in the audit. Generation includes per-episode support feature evaluation and head fitting. Query inference includes feature evaluation with each method's original implementation. The compiler only evaluates its selected pair with a factored basis, while the Legendre ridge methods evaluate the full donor bank. Disk export and process startup are excluded.

## Reproduce

Run this command from the workspace root with the original sibling `work/compiler` and `work/meta` folders available.

```powershell
python work/blind/verify.py
```

[Frozen protocol](protocol.md) · [Audit script](verify.py) · [Per-episode rows](rows.csv) · [Aggregate metrics and provenance](summary.json)
