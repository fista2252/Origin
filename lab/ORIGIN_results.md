# ORIGIN lab results

ORIGIN assembled small runnable models for held-out combinations of known components. The clearest gain came from the adaptive scalar compiler. It passed all 72 noisy-support episodes and all 48 periodic episodes in its frozen confirmation. The original compiler passed 50 and 2, respectively. On digits, simple baselines matched or beat the assembled networks on key metrics. In language, the generated weights contributed only a small part of the strongest hybrid's gain.

## Start here

Extract `ORIGIN_Lab.zip` and run this at its root with Python and NumPy.

```text
python -B demo.py
```

Expected output is a passing replay of mixed-wave task `fresh-1601-006` on 1,024 inputs, with NMSE **0.002335473895** against a threshold of **0.01**. The demo checks the full saved prediction vector and independently recomputes the score from the bundled targets. It uses a 4,170-byte model with 615 stored learned coefficients. The example was picked after scoring to illustrate a passing mixed-wave model.

## Scalar functions

NMSE is mean squared error divided by the variance of that episode's 1,024 clean query targets. The pass threshold is NMSE ≤ 0.01. Pair identities, coefficients and query labels were withheld from the fitted task head. The benchmark supplies known donor primitives and structured operation families.

| Run | Data split | Findings |
| --- | --- | --- |
| Original compiler validation | Six admissible validation pairs, 24 episodes on seed 404 | 24/24 passed, mean NMSE 0.000270. |
| Learned shrinkage validation | Same validation seed, shared Legendre donor features | Learned and fixed priors averaged 0.000280 and 0.000308 NMSE. With frozen MLP donors they averaged 0.00854 and 0.01175. |
| Original held-out test | Eight excluded pairs, 72 episodes over three seeds | Compiler 72/72 at mean NMSE 0.000222. Learned Legendre shrinkage 72/72 at 0.000230, fixed shrinkage 71/72 at 0.001917. Shuffled donors 0/72. The original callable donor search passed all 72 with mean NMSE 1.42 × 10⁻²¹. |
| Independent reserved-pair audit | Four previously unused pairs, 72 episodes per main condition over three new seeds | Compiler, learned shrinkage and fixed shrinkage all passed 72/72 with 32 clean labels. With eight labels they passed 71, 35 and 6. With 5% support noise they passed 49, 49 and 48. All failed the 24 substituted sine episodes. |
| Adaptive confirmation | Same four reserved pairs as the development study, fresh seeds and episode coefficients | Adaptive and original tied at 72/72 with 32 clean labels and 71/72 with eight. Adaptive passed 72/72 noisy episodes, 24/24 variable-frequency sine episodes and 24/24 mixed waves. The original passed 50/72, 2/24 and 0/24. |

The adaptive compiler fits tanh in output space so noisy labels outside the link's range still take part. If the initial models fit poorly and the task has at least 16 labels, it also tries one- and two-harmonic Fourier links. In confirmation its median CPU build time was 1.82 ms on the 32-label clean episodes, 1.85 ms on the noisy episodes and about 20.3–20.6 ms on periodic episodes. The original took 0.90–1.32 ms across those conditions. The dense donor fit took 32.6 ms on this run and used 165,888 scalar source observations. Build timings start from that shared bank and exclude file writes and startup. These tests cover new pairings of eight known primitives on a four-dimensional domain. The confirmation's periodic targets fit the supplied Fourier family.

The learned shrinkage gate used the same Legendre feature family as fixed shrinkage and 92,160 upstream task labels. Its reported GPU fit took 21.73 s. One poor fixed-prior product episode accounts for most of the original held-out mean difference. The learned prior improved 65 of 72 clean reserved episodes, while explicit program search was much more reliable at eight labels. The callable donor baseline had lower error and lower build and inference time in the original test and depends on having those original implementations at deployment.

## Transfer to a new scalar benchmark

On a four-dimensional benchmark with eight different donor functions, the sparse-index solver passed **168/168** synthetic confirmation episodes. The frozen adaptive comparator passed **54/168** and raw-input RBF ridge **4/168**. There were 24 episodes in each of seven families, with eight pair groups and eight triple groups repeated over three confirmation seeds. The expanded solver retains the frozen result for familiar sums and sines and learns a one-dimensional link when the familiar program fits poorly.

This solver receives 32 support labels per task and fits a fresh shared donor bank from 307,328 scalar observations. It searches projections over up to three donors and models unfamiliar links as regularized functions of one projection. Its exact donor-group recovery was 20/24 on pair arctan, 13/24 on softsign and 20/24 on the bump, despite passing all their predictions. Median CPU construction was 169–219 ms in the challenge families, after the 48 ms shared donor fit. Raw-input ridge had no donor access. The pilot separately tested an asymmetric link with unequal tail slopes. The bounded-link solver passed 2/8 asymmetric pairs and 0/8 asymmetric triples.

The affine-plus-residual follow-up used four new groups per arity and three fresh seeds. On asymmetric targets it passed **24/24** versus **2/24** for the bounded-link solver. Pair median NMSE fell from 0.01705 to 0.0000067. Triple median NMSE fell from 0.04288 to 0.0000135. Exact pair recovery fell from 12/12 to 8/12, while exact triple recovery stayed at 12/12. Both solvers passed all 24 arctan and all 24 linear-plus-tanh episodes. The new solver's family contains the linear-plus-tanh form. It approximates the asymmetric case with an affine term and a smooth residual. Across these conditions its median CPU build times were about 211–254 ms, versus 163–189 ms for the bounded-link solver.

## Digit detection and generation

- **Detection, locked test.** The standalone ReLU spline and exact probability product both had 3.01% balanced error on standard renders and 10.18% under a contrast, tint and noise shift. The product ranked examples better, with balanced average precision of 0.9984 and 0.9776, versus 0.9963 and 0.9715 for the spline. Both reuse the same independent digit and color heads. Five populations share the same 395 reserved original image IDs. Source backbone and attributes took a median 2.89 s to fit. The spline took 1.49 ms to construct per request and 137 ms for its measured one-model export.
- **Generation, initial evaluator.** A joint RGB judge recognized only 38.20% of real held-out pairs. Its 40.82% score for the assembled generator is difficult to interpret given that failure. The later factorized evaluation used the same generated sample sheet.
- **Generation, follow-up evaluator.** On 5,760 draws spanning 20 held-out digit/style pairs per run over three runs, the assembled generator scored 93.07% joint digit and palette recognition. A hand-coded colorizer scored 96.88% and a joint RGB VAE 97.29%. The assembled filter tracked the exact procedural stroke echo on matching grayscale draws at 0.000252 mean pixel RMSE, versus 0.062650 for the colorizer. Recognition and stroke fidelity measure different properties. The three runs reuse one dataset with rotated pair masks and fresh original-ID partitions. The assembler gets paired grayscale and rendered source examples, and the joint VAE gets RGB with digit and style labels.
- **Generation costs.** The grayscale VAE and five learned filters took a median 4.02 s to fit on CPU. The joint RGB VAE took 6.70 s with different targets, sample counts and optimizer budgets. Per-pair assembly took about 1 ms after the source fit, and the seed-41 median export took 36.20 ms. Both the assembled model and the joint VAE can generate a new pair without target fitting.

The digit experiments use hand-written glyphs plus synthetic color and style. They share the pinned scikit-learn copy of the 1,797-image UCI Optical Recognition of Handwritten Digits test split, credited to E. Alpaydin and C. Kaynak (1998), distributed by UCI under CC BY 4.0. Palette, echo and other rendering changes are generated by the experiment code. [UCI dataset and citation](https://doi.org/10.24432/C50P49) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [scikit-learn dataset documentation](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) · [Pinned data file](https://github.com/scikit-learn/scikit-learn/blob/1.8.0/sklearn/datasets/data/digits.csv.gz)

## Motion

Six digit/style and motion combinations were withheld. Across 144 clips from 24 latent draws per combination, the assembled model reached **0.291 px** center RMSE and **0.00557** full-frame RGB RMSE. The pooled motion fit reached 5.049 px and 0.05129. The constant-velocity control reached 31.332 px and 0.06461. Within the union of predicted and reference foreground pixels, their RGB RMSE values were 0.02553, 0.20603 and 0.24561. The inputs combine a generated glyph with one of three synthetic motion rules on a fixed background. The test measures recombination within these supplied appearance and motion families.

The three motion donors took 3.77 ms in total to fit on CPU. After those and the upstream glyph model were available, median target assembly took 0.203 ms, script and save 10.27 ms, and one 48-frame clip 6.32 ms to run. Reloaded outputs matched on all scored clips.

## Language

Each target author used 4,096 support characters from one novel and a 65,536-character query passage from another novel. Hyperparameters were selected from the support passage. The three fresh query novels were selected before scoring and reused the same support passages and frozen source checkpoint.

| Split | Result in bits per character |
| --- | --- |
| Three initial held-out novels | The generated head scored 2.5932, 2.7805 and 2.7580 in author order Austen, Carroll, Shelley. The adapted 5-gram scored 2.1346, 2.3462 and 2.3062. Both AdamW variants and the untouched source head also beat the generated head for each author. |
| Three fresh novels | The generated-head hybrid scored 2.1440, 2.3179 and 2.1718. Its improvement over the adapted 5-gram was 0.025–0.055 bits per character. Its improvement over the matched untouched-head hybrid was 0.0004–0.0015. The generated head alone improved two of three fresh queries against the source head. |

The source neural fit took 7.99 s on a GTX 1660 Ti. Initial neural head selection and generation took 0.068–0.141 s per author. Head-only AdamW took 1.20–1.29 s and achieved better loss in that run. Fresh hybrid selection and fit took 0.44–0.69 s per author. The results cover one seed and one support passage per author. Query characters are correlated. The archive contains learned arrays and n-gram counts. Project Gutenberg hosts the books listed in the lane report.

## Bundle map

Paths below are relative to the extracted archive. Lane reports document dependencies, settings, controls and reproduction commands. The CSV rows and JSON summaries carry the primary measurements.

| Lane | Entry point | Evidence and model |
| --- | --- | --- |
| Compiler | `work/compiler/REPORT.md` | Protocol in `bench.py`, source and raw validation/test rows, standalone model and query arrays in `test/` |
| Learned shrinkage | `work/meta/README.md` | Validation-trained donor/gate checkpoints, held-out model arrays, row and summary files |
| Independent holdout | `work/blind/README.md` | `protocol.md`, source and prediction hashes, rows and summary. Reuses the original compiler and frozen shrinkage checkpoints. |
| Adaptive compiler | `work/adaptive/README.md` | `protocol.md`, frozen source hashes, development and confirmation rows, standalone weights and replay arrays |
| Digit detection | `work/vision/README.md` | Pilot and locked-test audits and rows, four frozen detectors and pinned dataset |
| Digit generation | `work/generation/REPORT.md` | Both evaluator audits and rows, 20 frozen generators and genuine sample sheet in `confirmed/` |
| Language | `work/language/REPORT.md` | Source and target checkpoints, comparisons and data provenance in `results/` and `fresh/` |
| Transfer | `work/transfer/README.md` | Source, frozen protocol and scores, standalone model |
| Affine residual | `work/residual/README.md` | Frozen confirmation protocol, source hashes, raw rows and summary |
| Motion | `work/video/README.md` | Holdout audit, 144 scored clips summarized per cell, six exported generators, GIF, still and presentation inputs |

For a NumPy-only compiler replay from the archive root, run:

```text
python -I work/compiler/model.py work/compiler/test/example_weights.npz work/compiler/test/example_inputs.npy compiler_predictions.npy
```

With NumPy and PyTorch, these commands load exported models on CPU from the root:

```text
python -I work/generation/generate.py work/generation/confirmed/weights/digit8_styleE.pt generated_samples --count 3 --seed 1206
python work/language/hybrid.py --predict work/language/fresh/austen_hybrid.npz --prompt "She went to the "
python work/video/video.py work/video/results/weights/digit2_styleA_orbit.pt clips.npy --count 3 --seed 961
```

The broader scalar compiler benchmark uses SciPy. The motion presentation script uses Pillow. Use a fresh extraction for benchmark reruns, since some scripts write results in place. The bundled TorchScript exports have optional debug records removed to keep machine paths out of the archive. On CPU each release copy reproduced the corresponding original model's predictions exactly on sample inputs. Historical file sizes and export timings in lane reports are for the original exports. `EXPORTS.json` maps each measured original file hash to its packaged equivalent.
