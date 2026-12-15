# Generating held-out digit and style combinations

Twenty exported generators produced new 8×8 RGB glyphs for digit and style combinations omitted from training. Each generator takes a 10-value random latent and emits an RGB image. The learned composition reached 93.07% joint recognition over three runs. A joint RGB VAE and a hand-coded colorizer scored higher on recognition. The assembled model reproduced the intended spatial effect much more closely than colorization alone and matched a renderer given the exact style rules.

![Six generated samples for each held-out pair in the first run](confirmed/heldout_samples.png)

The sheet shows all 20 held-out pairs from seed 41, labeled digit and style. The six columns use the same first six fixed latent draws throughout, with each displayed RGB pixel expanded to 5×5 by nearest-neighbor scaling. Images came directly from reloaded model files. All six draws are shown for each pair.

## Data and construction

The 1,797 originals are real grayscale handwriting from the optical digits data distributed with scikit-learn. The five RGB styles in this experiment are synthetic. Each style has a distinct palette and a one-pixel directional stroke echo. Each run divides the original glyph IDs into 1,060 source, 395 evaluator and 342 reference IDs. These groups are disjoint within a run. Every digit appears in three source styles and has two held-out styles. The mask rotates across runs 41, 42 and 43. Within a run, all three admitted RGB versions of every source glyph go to the RGB baseline, producing 3,180 source RGB images. No RGB image for a held-out pair is created for model or evaluator fitting. Source digit shapes are available in grayscale, and each held-out style is observed on six other digits. The three runs reuse one underlying dataset with rotated masks and different image-ID partitions.

The factorized approach learns a digit-conditioned grayscale VAE and fits one 3×3 RGB filter per style using paired grayscale and rendered RGB source examples. Each style filter is fit by ridge regression on accepted source pairs. The paired grayscale is additional structure available to the factorized method. The joint baseline has digit and style labels and is trained on admitted RGB examples. For a requested pair, the compiler folds the digit one-hot vector into the decoder's first affine bias and installs the style filter after the decoder. The resulting fixed graph contains 31,774 learned scalar coefficients. It accepts arbitrary batches of latents of shape `[N, 10]` and returns `[N, 8, 8, 3]`. The encoder, color palette table, source data and target labels are absent from inference. The original optical data and file provenance are documented in the adjacent vision experiment. [Optical digits dataset documentation](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html)

## Results

Each generated method was scored on 96 draws for each of 20 held-out pairs in each of three runs, totaling 5,760 draws. The reference evaluator scored 2,052 rendered images of real held-out glyphs. The table reports the mean of the 60 pair-by-run scores. The digit evaluator sees normalized brightness only, and the color evaluator uses the nearest chromaticity centroid. Both were fit on evaluator glyphs from admitted combinations. The color column measures palette agreement. It cannot distinguish a directional echo, so echo fidelity is assessed separately using matching grayscale latent draws.

| Method | Digit and palette | Worst pair in any run | Within-pair pixel spread | Nearest source RMSE |
| --- | ---: | ---: | ---: | ---: |
| Assembled learned decoder and filter | 93.07% | 69.79% | 0.0790 | 0.0655 |
| Shared decoder and hand-coded palette | 96.88% | 84.38% | 0.0944 | 0.0845 |
| Joint conditional RGB VAE | 97.29% | 73.96% | 0.0590 | 0.0825 |
| Shared decoder and exact procedural renderer | 93.06% | 69.79% | 0.0790 | 0.0655 |
| Real held-out glyphs with rendered styles | 86.48% | 57.58% | 0.1040 | 0.0676 |

Palette recognition was 100% for every method. With the same grayscale draws, the learned filter differed from the exact procedural renderer by 0.000252 mean pixel RMSE on the 0–1 scale. The hand-coded colorizer differed by 0.062650. This comparison gives the exact renderer privileged knowledge of the palette, echo and renderer equations. The assembled model's accuracy by run was 94.69%, 91.88% and 92.66%. Its weakest pair was digit 9 in blue style C in seed 41, followed by digit 7 in blue style C in seed 43. Recognizer scores favor clearly shaped samples, which can account for generated samples scoring higher than real stylized test glyphs.

Pixel spread is the root mean within-pair RGB variance across pixel channels. The assembled generator varied more than the joint RGB VAE, while real handwriting varied more than either. For proximity, each output was compared against source glyphs of its intended digit after those glyphs were re-rendered with the held-out style for evaluation only. None of the assembled samples fell within 0.015 per-pixel RGB RMSE of a restyled source glyph. Their mean nearest-neighbor error was close to the real reference group's. This distance check cannot rule out memorization or establish distribution coverage. The different rendering rules also affect cross-method distance.

The initial shared-RGB judge learned the same pair dependence it was meant to detect. It recognized just 38.20% of held-out combinations on real stylized originals. Under this judge, assembled, hand colorizer, joint RGB VAE and exact renderer scored 40.82%, 50.35%, 49.50% and 40.78%, respectively. The factorized judge was introduced after observing this failure, so treat its results as a follow-up measurement. The generated contact sheet is byte-identical between the two evaluations.

## Cost and standalone verification

On this Windows machine with two CPU threads, median source training was 4.02 seconds for the grayscale VAE and all five learned filters. Median joint VAE training was 6.70 seconds. Source fit times include model and optimizer initialization. These models use different targets, sample counts and update budgets, so the timing does not give a controlled speedup estimate. The joint RGB VAE can also sample a held-out pair with zero target training when given its labels at inference.

Pair-specific assembly took 0.90–1.17 ms across the three per-run medians, with no target examples, optimizer steps or filtering of samples. Seed-41 median tracing and serialization took 36.20 ms per file. These measurements exclude evaluator fitting and illustration. The 20 seed-41 files are about 132 kB each and their outputs matched the in-process models exactly. A fresh isolated Python process using only `generate.py` and `digit8_styleE.pt` emitted three PNGs from a different latent seed. TorchScript produced deprecation warnings under the tested PyTorch 2.14.1+cu126 build. The saved models were verified on its CPU runtime.

The experiment assumes the grayscale and RGB style decomposition and tests it on procedural, spatially simple styles. It establishes a reusable assembly path for this task. The joint VAE's recognition and the exact renderer's fidelity leave no evidence of general superiority or of transfer to high-resolution or natural image generation.

## Reproduce

Run from the experiment directory with Python, NumPy and PyTorch. Set `--data` to the local pinned `digits.csv.gz` if the adjacent vision directory is absent. The data SHA-256 is checked before training.

```powershell
python experiment.py --output confirmed
python experiment.py --judge shared-rgb --output pilot
python -I generate.py confirmed/weights/digit8_styleE.pt samples --count 3 --seed 1206
```

The factorized evaluator results, first-run sample sheet and exported weights are under `confirmed/`. The original shared-RGB judge records are under `results/`. Each run writes a per-pair CSV, an aggregate JSON file and a split audit that records the original glyph IDs, admitted pairs, held-out pairs and timing.
