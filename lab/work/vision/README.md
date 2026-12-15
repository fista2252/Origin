# Standalone weights for unseen color–digit combinations

This experiment generated a complete image-to-score network for an unseen color–digit request without fitting any of its parameters on examples of the requested pair. On a locked test set, a compiled ReLU approximation of independent attribute confidence reached **3.01% balanced error** on standard renders and **10.18%** after a rendering shift. A simpler product of the same attribute probabilities matched those error rates and had higher average precision. The main gain came from reusable attribute classifiers and the supplied conjunction. The ReLU compiler preserved their decisions at comparable aggregate error and packaged the result as a standalone graph.

## Locked evaluation

The inputs are 8×8 grayscale images of real handwriting, reproduced from the optical digits data distributed by scikit-learn. Color, brightness, tint and sensor noise are rendered. Each training population excludes one of five colors per digit, two digits per color, for ten excluded pairs. Across the five confirmation populations, every possible pair is excluded once. The original digit IDs are disjoint among source training, source validation, the supervised comparison pool and the test set within each population. The 395 test IDs were reserved globally before the pilot. Confirmatory populations reuse those IDs with different nuisance draws, source splits, model initializations and excluded combinations. Treat population results as repeated evaluations of one dataset. [Dataset documentation](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) · [Pinned data file](https://github.com/scikit-learn/scikit-learn/blob/1.8.0/sklearn/datasets/data/digits.csv.gz)

Each confirmation population has 954 source training originals (3,816 allowed RGB images), 181 source validation originals (724 allowed images), 267 direct-supervision originals (1,335 images) and 395 test originals (1,975 images in each condition). Runtime assertions check every rendered source training and validation pair. Both sets contain exactly the 40 admitted pairs. The supervised comparison has examples of all 50 pairs from its separate original-ID pool. It is unavailable to every zero-target method. The shift re-renders test originals with lower contrast and greater color tint, channel-gain drift and pixel noise. Neither the standard renders nor the shifted renders are available for threshold fitting.

The target is a binary detector for one requested digit and one requested color. Positive errors receive 50% of the balanced-error weight. False positives on the right digit in the wrong color and the right color with the wrong digit receive 25% each. Macro averages give equal weight to each pair, then each population. Balanced AP uses the same case-control weights. All-image AP uses every image, including the easy negatives and their natural class imbalance. See the per-pair CSV for all four error strata and the sample counts.

## Weight construction

A two-hidden-layer source network predicts digit and color from RGB with independent readout heads. Given a request such as green zero, replace the two output tables by 13 affine rows. Each row subtracts one competing class’s weights and bias from the desired class’s weights and bias. Every stored row is attributable to a known comparison. A frozen network makes these comparisons directly on images.

- **Margin conjunction.** Apply a ReLU reduction to form the minimum rival margin. The identity `min(a,b) = a - ReLU(a-b)` implements each reduction. Score ≥ 0 exactly represents both desired classes winning, away from ties. Scaling the two families of comparisons by their source-validation median top-two gap changes confidence while preserving the decision.
- **Signed constraint violations.** Inside the decision region, return the smallest positive margin. Outside it, return the negative sum of violated margins. This preserves the hard decision and changes its ranking of negatives.
- **Exact probability product.** Recover each desired class’s categorical probability by applying softmax to its zero self-comparison and all negated rival margins. Multiply the two probabilities. The decision threshold is chosen from allowed source-validation pairs.
- **ReLU spline confidence.** Express the log product as the negative sum of two `log1p(sum(exp(-margin)))` terms. Replace `exp` and `log1p` with piecewise-linear interpolants. Construct the ReLU coefficients analytically from the adjacent segment slopes at fixed knots. The scalar decision threshold is chosen from allowed source-validation pairs. The emitted graph evaluates affine operations, ReLU, sums and fixed-coefficient multiplication. It uses neither softmax nor an exponent or logarithm at inference.

The add and probability-product comparators get exactly the same source attribute logits and allowed validation images as the spline. The target-only ridge transfers weights from 40 balanced one-vs-rest heads trained using source pair labels on a source-pair backbone. Descriptor similarity is an RBF kernel over shared digit and color identity. Attribute ridge also uses the attribute backbone and adds a kernel over observed attribute-logit profiles. Both ridge thresholds are learned on validation scores using leave-one-pair-head-out prediction on allowed tasks. Each held-out head is synthesized without seeing its target labels. The supervised comparisons are a 50-class RGB network trained from scratch on the separate oracle pool and balanced binary ridge heads trained on the same pool with frozen source attribute features. The shuffled control uses irrelevant trained digit and color readout rows via fixed nonidentity permutations. Digit-only and color-only ablations omit the other half of the request.

## Results

| Method | Standard BER | Shifted BER | Standard balanced AP | Shifted balanced AP | Standard all-image AP | Shifted all-image AP |
|---|---:|---:|---:|---:|---:|---:|
| ReLU spline confidence | 3.01% | 10.18% | .9963 | .9715 | .9748 | .8338 |
| Exact probability product | 3.01% | 10.18% | .9984 | .9776 | .9800 | .8389 |
| Supervised frozen-feature ridge | 4.41% | 15.92% | .9909 | .9453 | .9203 | .6962 |
| Supervised RGB network | 5.14% | 16.89% | .9942 | .9628 | .9486 | .7602 |
| Additive margins, source-tuned | 6.17% | 20.90% | .9951 | .9593 | .9549 | .7604 |
| Additive margins, zero threshold | 6.50% | 11.20% | .9951 | .9593 | .9549 | .7604 |
| ReLU margin conjunction | 6.98% | 17.95% | .9981 | .9760 | .9769 | .8222 |
| Signed constraint violations | 6.98% | 17.95% | .9973 | .9743 | .9755 | .8265 |
| Target-only weight ridge | 16.37% | 18.45% | .9811 | .9283 | .8612 | .6235 |
| Attribute weight ridge | 24.32% | 23.31% | .9797 | .9186 | .8325 | .5596 |
| Color only | 25.00% | 30.45% | .6009 | .6286 | .0846 | .0891 |
| Digit only | 30.83% | 33.20% | .5684 | .5948 | .1440 | .1476 |
| Shuffled attributes | 50.04% | 50.14% | .5311 | .5229 | .0265 | .0228 |

The spline and probability product have the same population-level balanced error in every standard and shifted population at the recorded precision. The hard conjunction has strong AP and a conservative fixed decision boundary, which accounts for the gap between ranking and decision quality. Source validation selected the probability/spline threshold on admitted pairs, and held-out performance survived the color and noise shift at a higher error rate. Source digit accuracy was 93.60% standard and 86.34% shifted. Source color accuracy was 100.00% standard and 88.65% shifted.

One population’s common source preparation took a median of 68 ms to load, split and render the admitted training and validation images and 2.89 s to fit the two attribute heads and backbone. Computing source-validation margin scales took 2.21 ms. The spline threshold procedure took 225 ms once across 40 allowed pairs. The direct-supervision RGB model took a median 0.83 s for a 50-class model across the separate labeled pool. It had fewer images and a distinct source of supervision. An already-prepared source supports additional requests using per-pair weight construction and export time.

| Method | Weight construction per target, median | Frozen file | Export time, one model |
|---|---:|---:|---:|
| ReLU margin conjunction | 0.89 ms | 136,552 B | 552 ms |
| Signed constraint violations | 0.82 ms | 136,785 B | 256 ms |
| Exact probability product | 0.82 ms | 134,734 B | 157 ms |
| ReLU spline confidence | 1.49 ms | 138,029 B | 137 ms |

Construction copies the backbone and emits pair-specific rows plus reducer constants. It excludes serialization and common source costs. The compiled models each carry 32,357 learned coefficients before freezing. The spline adds 220 analytically computed fixed coefficients, plus its shared decision threshold. Fresh-process inference measured approximately 0.27 ms for the exact product and 0.77 ms for the spline on a batch of 256 synthetic inputs. Export timings are one-shot and include tracing, freezing and writing. The first export also includes JIT warm-up. The spline offers a ReLU-only deployment graph at a measurable operation cost. The signed violation score preserves the same hard decisions as the margin conjunction.

This study uses single-object, low-resolution scenes with synthetic colors and a supplied digit–color schema. The direct-training comparison uses a deliberately separate, smaller pool of labeled images. The experiment establishes zero-target fitting for this task family. It leaves automatic task decomposition, multi-object binding, generalization beyond the seen attributes and speed at a matched quality budget unresolved.

## Reproduce and load the standalone detectors

Run in this directory with Python, NumPy and PyTorch. The bundled dataset’s SHA-256 is checked by the experiment. The script limits itself to two CPU threads. The versions and exact source and test ID sets are recorded in `confirm_audit.json`.

```powershell
python experiment.py --confirm --seeds 41 42 43 44 45 --name confirm
python summarize.py confirm
```

The `*_seed41_digit0_color1.pt` files detect color-1 zero, where color 1 is the green-tinted palette row in `experiment.py`. Each file takes a float32 matrix of shape `[batch, 192]` with channel-last flattened RGB values in `[0, 1]` and returns a centered score for each image. A score ≥ 0 is positive. Tracing uses a zero tensor solely to define the input shape. Each export was checked on a different batch size after reload and then exercised from a process that imports PyTorch without the experiment’s code or weights. The JIT warning about feature widths refers to constant class counts, and batch size was verified with batches of 1, 256 and 257.

```python
import torch

detector = torch.jit.load('spline_seed41_digit0_color1.pt').eval()
rgb_images = torch.zeros((4, 8, 8, 3), dtype=torch.float32)
with torch.inference_mode():
    scores = detector(rgb_images.reshape(-1, 192))
    detected = scores >= 0
```

The pilot CSV and audit record the preliminary three populations before the spline was added. The confirmatory model and thresholds were selected before evaluating the globally reserved IDs. The confirmation was rerun with the same learned models and a zero-tensor tracing example to confirm that the artifact export used no test image values.
