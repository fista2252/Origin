# ORIGIN

ORIGIN generates portable ReLU neural networks from labeled numeric CSV files. The training command chooses or builds features from your examples, solves for the output weights, and exports the resulting network. Use it for classification with named labels or regression with a single numeric target.

## Get started

On Windows, double-click `Start_ORIGIN.cmd` to open the desktop app. The app can generate a model from a CSV and use an exported model to predict on another CSV. See [desktop setup and controls](DESKTOP.md).

For the command line, open a terminal in the extracted ORIGIN directory. Training needs Python 3.10 or newer, NumPy, and SciPy. The standalone inference script needs only NumPy.

```powershell
python -m pip install -r requirements.txt
python models/digits/model.py --data benchmarks/digits_blind.csv --out digits_predictions.csv
python models/airfoil/model.py --data benchmarks/airfoil_blind.csv --out airfoil_predictions.csv
```

Both pretrained example models ship with the package. The CSV keeps all input columns and appends a `prediction` column containing the original class labels or the predicted numeric value. The bundled digits data has one feature per pixel. You can omit the `target` column from a prediction CSV. Prediction looks up columns by name, so their order can differ from the training CSV.

To regenerate the packaged examples, use Opus for digits and the default ORIGIN engine for airfoil. Omit `--engine opus` and choose a fresh output directory to build the default-engine digits model from the same support rows. Use new output directories if you run either command again.

```powershell
python origin.py train --data benchmarks/digits_support.csv --target target --task classification --seed 1931 --engine opus --out runs/digits
python origin.py train --data benchmarks/airfoil_support.csv --target target --task regression --seed 1931 --out runs/airfoil
python origin.py predict --model runs/digits --data benchmarks/digits_blind.csv --out digits_predictions.csv
```

For a small regression example, the input is current through an ideal 12 Ω resistor and the target is voltage.

```powershell
python origin.py train --data examples/resistor_train.csv --target voltage_v --task regression --out models/resistor
python origin.py predict --model models/resistor --data examples/resistor_input.csv --out resistor_predictions.csv
```

The three resistor inputs should produce approximately 3 V, 9 V, and 15 V. For a regression run on measured data, use `benchmarks/airfoil_support.csv` for training and `benchmarks/airfoil_blind.csv` for prediction, both with the target `target`.

## Use your data

Save a UTF-8 CSV with a header row, one example per row, and unique column names. Every column except the target is treated as a feature. Provide finite numbers for those columns and encode categorical features numerically before training. For classification, provide one label per row. Labels are encoded to one-hot vectors internally and decoded back to the original text when predicting. For regression, provide a finite numeric target.

The default engine supports 8–1,500 training rows, up to 256 inputs including donor features, and up to 20 classes. Train into a new directory for each run. To choose a different validation split, pass `--seed 123`. Use `--prediction-column NAME` if the input already has a `prediction` column. Omit `--out` from the prediction command to print CSV to the terminal.

| File | Contents |
| --- | --- |
| `model.py` | Standalone NumPy model with embedded weights. Copy this single file to another machine for inference. |
| `model.json` | Input order, class labels, network structure, and generator details. |
| `weights.npz` | Dense weight matrices and bias vectors. Keep beside `model.json` for CLI prediction or donor reuse. |

To use the standalone module from Python, place `model.py` beside your script and import it. Each row must follow `input_columns`; `predict_scores` returns raw network outputs in `classes` order for a classifier.

```python
from model import input_columns, predict

values = [[0.25], [0.75], [1.25]]
print(input_columns)
print(predict(values))
```

## Reuse neural features

Train donor networks on related tasks with the same named input columns. Pass one `--donor` per model directory when training the new task. These commands train a donor on digits 0–4, another on digit parity, and use their learned features for a new classifier of digits 5–9.

```powershell
python origin.py train --data benchmarks/digits_donor_support.csv --target target --task classification --out models/low-digits
python origin.py train --data benchmarks/digits_parity_support.csv --target target --task classification --out models/parity
python origin.py train --data benchmarks/digits_transfer_support.csv --target target --task classification --donor models/low-digits --donor models/parity --out models/transfer
python models/transfer/model.py --data benchmarks/digits_transfer_blind.csv --out transfer_predictions.csv
```

The default engine reads each donor's last hidden layer, or its output if the donor has no hidden layer. The new network uses those activations alongside your raw features. If their combined width exceeds 256, it fits principal-component projections on the new training examples and embeds the projections with the weights. Use `--donor-layer output` to reuse the donors' final scores instead. The fused export contains the required weights and runs by itself.

### Opus engine

Pass `--engine opus` to generate a single-hidden-layer ReLU network. With donors, Opus evaluates several combinations of reused and newly generated units on the support data and exports the selected combination as one network. Train Opus donors on the same feature names as the new task. To run the preceding example with Opus, add `--engine opus` to all three training commands and choose fresh output directories.

## Export to PyTorch

With PyTorch installed, export and load a TorchScript model. The export supports both plain and fused networks, takes a two-dimensional numeric tensor, and emits raw output scores. Use `model.json` for feature names and class labels.

```powershell
python -m pip install torch
python export_torch.py --model models/resistor --out resistor.pt
```

```python
import torch

model = torch.jit.load("resistor.pt").eval()
with torch.inference_mode():
    voltage = model(torch.tensor([[0.25], [0.75], [1.25]]))[:, 0]
print(voltage)
```

Run `python -m unittest -v test_cli` to check training, prediction, and transfer end to end. See [benchmark results and protocol](REAL_RESULTS.md), [few-shot donor reuse results](REUSE.md), and [dataset sources and licenses](benchmarks/README.md).
