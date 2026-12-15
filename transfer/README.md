# ORIGIN Transfer

Generate a standalone handwriting classifier from a frozen source model. Choose a binary group of digits with zero examples for the requested membership task, or build a classifier for digits 5–9 from 1, 3, or 5 labeled examples per digit.

## Start a run

Open a terminal in `transfer/` in the GitHub checkout, or in `ORIGIN_Transfer/` if using the extracted bundle. Use Python 3.10 or newer. The zero-shot path needs NumPy. The few-shot paths also need PyTorch and run on CPU.

```powershell
python -m pip install -r requirements.txt
```

On Windows, `Start_ORIGIN_Transfer.cmd` opens an interactive menu. It uses a local `.venv` when present and accepts a Python executable via the `ORIGIN_PYTHON` environment variable. You can also run commands directly.

```powershell
python transfer.py zero
python transfer.py zero --positive 0,4,6,9 --out runs/custom-group
python transfer.py few --shots 3
python transfer.py few --classes 5,7,9 --shots 3 --method reconstruction
```

Each run writes a fresh directory under `runs/` by default. It contains the standalone weights, labeled predictions, held-out inputs, and metrics with donor and model SHA-256 digests. The few-shot runs also save the labeled support examples they used. Supply `--out` to name a new directory.

- **Zero-shot.** Enter one to nine distinct digits. ORIGIN compiles a new network from a donor that learned binary codes covering all ten digit identities. The requested grouping uses zero labeled membership examples, and the program scores the generated model on the donor's 450 frozen held-out row IDs.
- **Few-shot.** Enter two to five digits from 5–9. ORIGIN takes the requested number of labeled rows per digit from the bundled support split. The default `original` method uses the donor trained to classify digits 0–4 and solves a ridge head. The optional `reconstruction` method uses a donor trained to reconstruct images of digits 0–4 and fits a new head using a saved source covariance prior and the labeled support examples. Prediction reloads the standalone TorchScript model and receives only pixel columns.

## Recorded results

The prebuilt prime classifier scores 446 of 450 held-out images correctly (99.11% accuracy, 98.99% balanced accuracy). The package also includes a custom zero-shot task and two generated few-shot classifiers with inputs, labeled predictions, and exact scoring commands. See the [recorded examples](proof/README.md).

Full five-digit averages across 13 predefined support draws and a fixed set of 421 query images:

| Method | 1 example per digit | 3 examples per digit | 5 examples per digit |
|---|---:|---:|---:|
| Original trained convolutional donor with ridge | 58.03% | 74.64% | 79.48% |
| Random convolutional features with ridge | 66.73% | 84.74% | 89.24% |
| Augmented raw-pixel RBF | 53.81% | 87.48% | 91.47% |
| Reconstruction donor with covariance head, exploratory | 70.97% | 85.95% | 90.99% |
| Strongest control per shot count in the exploratory comparisons | 72.36% | 87.63% | 92.11% |

The exploratory follow-up reused the query set. Its reconstruction donor improved on the original trained donor, while raw or random-feature controls achieved the highest reported score at each shot count. See the exact protocols and all controls in the [zero-shot report](zero/README.md) and [few-shot report](fewshot/README.md). The research metrics retain the byte counts of the original TorchScript exports before packaging shortened source filenames in their debug records.

To rerun the zero-shot sweep or reconstruction comparison from the package root, pass the packaged dataset paths explicitly.

```powershell
python zero/evaluate.py --data data/digits.csv.gz --out zero_repeat.json
python fewshot/followup.py --data data/digits.csv.gz --splits data/splits.json --output-dir reconstruction_repeat
```

## Use your own input

Pixel inputs are raw intensities from 0 to 16, flattened from an 8×8 image in row order. Zero-shot prediction reads headerless CSV or NumPy arrays with 64 columns. Few-shot inputs have headers `f00` through `f63`. Add a final `target` column for labeled support, with at least two distinct labels from 5–9.

```powershell
python zero/build.py --positive 2,3,5,7 --out primes.npz
python zero/predict.py --model primes.npz --input pixels_headerless.csv
python fewshot/generate.py build --donor fewshot/donor.pt --support my_support.csv --output digits.pt
python fewshot/generate.py build --donor fewshot/donor_reconstruct.pt --opus-prior fewshot/reconstruct_opus_prior.npy --support my_support.csv --output digits_reconstruction.pt
python fewshot/generate.py predict --model digits_reconstruction.pt --input my_pixels.csv --output digit_predictions.csv
```

## Data credit

The 1,797 8×8 images are from the Optdigits test corpus supplied by UCI, as packaged by scikit-learn's `load_digits`. The original file is included as `data/digits.csv.gz`. The few-shot CSVs add headers and partition source rows into disjoint support and evaluation sets. `data/splits.json` records the upstream row IDs.

E. Alpaydin and C. Kaynak, *Optical Recognition of Handwritten Digits* (1998), UCI Machine Learning Repository. [Dataset and CC BY 4.0 license](https://doi.org/10.24432/C50P49) · [scikit-learn documentation](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html)

The [SHA-256 manifest](SHA256SUMS.txt) covers the distributed bundle files. From this directory, use `sha256sum -c SHA256SUMS.txt` on systems with GNU Coreutils.
