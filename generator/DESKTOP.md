# ORIGIN on Windows

Extract the release and double-click `Start_ORIGIN.cmd`. It looks for Python 3.10 or newer with Tk, NumPy, and SciPy. If Tk is available and the numerical packages are missing, the launcher offers to install them into a `.venv` folder next to the app. That first setup needs access to the Python package index. Generation and prediction then run locally.

1. Choose **Digits**, **Airfoil**, **Resistor**, or **Custom CSV**. For a custom CSV, browse to your labeled training data and choose its target column and task.
2. Select **ORIGIN** or **Opus**, then choose where to save models. The **Prediction CSV** field is optional. The bundled datasets prefill this field with example inputs. Clear it to generate only the model.
3. Click **Generate**, then **Open model folder**. Each run gets its own timestamped directory.

The output contains `model.py`, `model.json`, and `weights.npz`. A run with prediction input also produces `predictions.csv`. Copy `model.py` on its own to run the model anywhere with Python and NumPy. Custom feature columns must contain finite numbers. See [README.md](README.md) for CSV details and donor reuse through the command line.

## Set up manually

If Python is missing, install Python 3.10 or newer with Tcl/Tk support, then use these commands from the extracted folder. You can also set `FORGE_PYTHON` to the full path of an existing `python.exe` that has the required packages.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\Start_ORIGIN.cmd
```

To verify model generation and standalone prediction without opening a window, run the bundled resistor example. Use a new output directory for each run. The predictions should be approximately 3, 9, and 15 volts.

```powershell
.\Start_ORIGIN.cmd --smoke .\models\resistor-check
Get-Content .\models\resistor-check\predictions.csv
```
