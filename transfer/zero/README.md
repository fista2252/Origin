# ORIGIN digit membership compiler

`build.py` takes a subset of digit labels and produces a standalone binary image classifier. Compilation uses the frozen `source.npz` and the requested labels. It reads no images and runs no optimizer. Given the source's seven auxiliary logits, each digit scores the dot product with its signed codeword. The compiled classifier returns the highest positive digit score minus the highest negative digit score, with zero assigned to the positive group. A ReLU network implements the maxima using `max(a, b) = ReLU(a - b) + b`.

## Compile and predict

Run these commands from this directory with Python and NumPy installed.

```text
python build.py --positive 2,3,5,7 --out primes.npz
python build.py --positive 0,2,3,6,8 --out arbitrary.npz
python build.py --positive 3 --out digit3.npz
python predict.py --model primes.npz --input pixels.csv
```

Use a headerless CSV with one flattened 8 × 8 grayscale digit per row, or a NumPy file shaped `(n, 64)`, `(n, 8, 8)` or `(8, 8)`. Pixel values range from 0 to 16. The prediction CSV contains a binary label followed by the signed margin. The standalone runtime needs only `predict.py`, NumPy, and the compiled file. Rejecting all digits or accepting all digits is outside this compiler's nonempty proper subset interface.

## Evaluation

The frozen model learned seven balanced binary label partitions from 1,347 digit images. Digit labels were used to construct the auxiliary supervision, which totaled 9,429 binary label assignments. The codebook's minimum Hamming distance was 3. Training the frozen model took 4.41 seconds over 120 epochs on one CPU thread. Its ten-way codeword decoder achieved 98.00% accuracy on 450 held-out images, compared with 98.44% for the directly supervised digit head and 99.11% for raw-pixel 1-nearest-neighbor retrieval.

Balanced accuracy on the original 13 tasks was measured using the same split. The shuffled column averages 32 derangements of the mapping from codes to digit labels. The direct head used digit labels alongside the auxiliary supervision. Retrieval used the 1,347 labeled training images as references.

| Positive labels | Compiled | Direct digit head | Pixel 1-NN | Shuffled mapping | Opus 5.5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Primes | 98.99% | 98.62% | 100.00% | 41.65% | 98.06% |
| 0–4 | 98.44% | 99.11% | 99.33% | 43.97% | 98.00% |
| 0, 2, 3, 6, 8 | 99.11% | 99.11% | 99.33% | 47.00% | 98.88% |
| Digit 3 | 96.74% | 98.91% | 97.70% | 44.88% | 100.00% |
| Mean across all 13 named tasks | 98.88% | 99.09% | 99.52% | 44.51% | 98.68% |

The Opus 5.5 comparator used the same frozen auxiliary logits and fit a small readout on synthetic examples generated from the codebook for each of the 13 named tasks. Its default settings were used, and its synthetic head fit took a median 160 ms. That timing excludes serialization.

The exhaustive check compiled and reloaded all 1,022 nonempty proper subsets. All evaluations reused the same 450 held-out images. Each subset and its complement describe the same partition with reversed labels.

| Subsets | Count | Mean balanced accuracy | 5th percentile | Median | 95th percentile | Range |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seven auxiliary partitions and their complements | 14 | 99.05% | 98.66% | 98.89% | 99.56% | 98.66–99.56% |
| Other subsets | 1,008 | 98.89% | 98.15% | 98.89% | 99.68% | 96.74–100% |

The direct signed-code reference and compiled classifier agreed on every binary decision. The maximum absolute margin difference was 0.0000611. The primes classifier also reproduced all 450 margins in an isolated Python process with only its compiled file, prediction script, and input. Median file compilation and serialization took 4.13 ms. Median file load plus inference on 450 images took 9.31 ms. Compiled models occupied 44,847–45,621 bytes.

Run the sweep with `python evaluate.py --data digits_source.csv.gz --out repeat.json`. This expects the existing headerless digits dataset with 64 pixel columns and the digit label in column 65, in its original order. The source model and recorded split are read from this directory. See [metrics.json](metrics.json) for the original baselines and [evaluation.json](evaluation.json) for the sweep and Opus comparison. To reproduce source training with a separate output directory, run `python experiment.py --data digits_source.csv.gz --out-dir retrained` with PyTorch installed.

The compiler recombines the labels represented in its frozen source. Its scores are uncalibrated margins. The experiment used one split of one handwritten-digit dataset, so it gives no estimate of accuracy on unfamiliar symbols, writing conditions, or new label domains.
