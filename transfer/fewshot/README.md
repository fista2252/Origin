# Few-shot convolutional weight reuse

The original benchmark trained a 10,584-parameter convolutional encoder on 500 labeled examples of digits 0–4. It froze the encoder and solved a new affine ridge head using 1, 3, or 5 labeled examples per class of digits 5–9. Each of 13 support draws used nested shot counts and the same 421 target query rows. The donor reached 100% accuracy on the separate 401-row source holdout, while its target ridge head lost to the identically initialized random encoder at every shot count on average.

| Method | 1 shot | 3 shots | 5 shots |
|---|---:|---:|---:|
| Supervised CNN + ridge | 58.03% | 74.64% | 79.48% |
| Random CNN + ridge | 66.73% | 84.74% | 89.24% |
| Raw pixels + RBF ridge | 55.69% | 87.16% | 91.05% |
| Augmented support pixels + RBF ridge | 53.81% | 87.48% | 91.47% |

`metrics.json` contains the fixed row IDs, per-draw metrics, paired support-draw intervals, and timings. [`scores.csv.gz`](scores.csv.gz) contains row-level scores. The original run trained in 5.57 s on a GTX 1660 Ti and used a CPU fit for each target head. At five shots, the supervised ridge head took a median 6.78 ms to build and 10.73 ms to score the 421 query rows.

## Exploratory follow-up

The same 500 source pixels trained a denoising CNN with a decoder and a penalty for different embeddings of affine views. This used source images without labels. A second comparison used the Opus-supplied shrinkage LDA head with a covariance prior from the frozen encoder's source features and a support-only class mean. The affine prior estimates covariance from changes in source features under the same small transformations applied to support. The support-only variant uses the target examples to estimate any available within-class covariance.

The original query IDs were reused after the original results were known. Target query labels were used for scoring after all models were compiled. Treat comparisons as exploratory and bootstrap intervals as variability over support draws conditional on the fixed query rows.

| Feature / head | 1 shot | 3 shots | 5 shots |
|---|---:|---:|---:|
| Reconstruction CNN / ridge | 60.24% | 75.88% | 80.78% |
| Raw pixels / Opus LDA | 65.59% | 85.25% | 89.90% |
| Raw pixels / affine-prior LDA | 65.52% | 86.95% | 90.85% |
| Raw pixels / support-only LDA | 72.36% | 86.72% | 90.17% |
| Supervised CNN / Opus LDA | 64.39% | 80.98% | 85.73% |
| Supervised CNN / affine-prior LDA | 62.31% | 79.04% | 85.20% |
| Supervised CNN / support-only LDA | 58.72% | 76.25% | 83.04% |
| Random CNN / Opus LDA | 68.90% | 87.63% | 91.76% |
| Random CNN / affine-prior LDA | 63.73% | 87.45% | 92.11% |
| Random CNN / support-only LDA | 68.28% | 86.39% | 91.25% |
| Reconstruction CNN / Opus LDA | 70.97% | 85.95% | 90.99% |
| Reconstruction CNN / affine-prior LDA | 63.29% | 85.75% | 90.48% |
| Reconstruction CNN / support-only LDA | 60.52% | 78.60% | 87.41% |

Reconstruction recovered 1.10–2.21 percentage points over supervised ridge and trailed random ridge at all three shot counts. With the same Opus head, reconstruction led random by 2.06 points at one shot, with a paired 95% interval of −0.69 to +5.17 points. At three and five shots it trailed by 1.68 and 0.77 points. The highest observed one-, three-, and five-shot results were 72.36% for support-only raw LDA, 87.63% for random CNN with Opus LDA, and 92.11% for random CNN with the affine prior. These results leave the case for learning a transferable encoder unresolved on this split.

`followup_metrics.json` and [`followup_scores.csv.gz`](followup_scores.csv.gz) contain all variants, intervals, and raw predictions. `donor_lda.py` contains the reviewed NumPy comparator supplied by Opus. Training the reconstruction donor took 3.55 s on the GTX 1660 Ti. Two runs with the same seed produced slightly different CUDA-trained weights. The included checkpoint and exports identify the run recorded in the follow-up files.

## Build and predict

Run from this directory using Python with NumPy and PyTorch. Support CSVs have a header, 64 ordered pixel columns in the range 0–16, and a final integer label column with at least two distinct classes from 5 through 9. Query CSVs take the same 64 pixel columns and can have a final label column. Predictions contain the chosen digit and one score for each of the five classes.

```bash
python generate.py build --donor donor.pt --support support.csv --output model.pt
python generate.py build --donor donor_reconstruct.pt --support support.csv --output reconstructed.pt
python generate.py build --donor donor_reconstruct.pt --opus-prior reconstruct_opus_prior.npy --support support.csv --output reconstructed_opus.pt
python generate.py predict --model reconstructed_opus.pt --input query.csv --output predictions.csv
```

The `digits5to9*.pt` exports already include the encoder and head fit for seed 1931 at five shots. Predict directly with these files using only the exported model and query CSV. The reconstruction ridge and Opus exports reloaded with exact score agreement on all 421 query rows.

`benchmark.py` reruns the original experiment and writes results beside the script. Run it in a disposable copy, passing `--data ../data/digits.csv.gz --splits ../data/splits.json` from this directory. `followup.py` uses the original checkpoints and protocol as its reference. Pass the same data options and use `--output-dir PATH` for a separate follow-up run.
