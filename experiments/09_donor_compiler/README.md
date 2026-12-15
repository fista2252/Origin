# ORIGIN V1 standalone experiment

The compiler uses 32 or 64 labeled points to choose up to three trained donor networks and fit a small interaction head. The export runs independently on eight-dimensional inputs. Its learned scalars are the selected donor transforms and the fitted interaction coefficients. Each source network was independently optimized on an individual source function. The target test uses fresh labels sampled from the underlying functions and contains combinations that the donor networks never saw during fitting.

## Results from 15 December 2026

This was ORIGIN's first frozen test of sparse assembly from independently trained 103,041-parameter donors. The protocol was fixed locally before scoring and published afterward. There were 24 task draws per main composition condition and 16 per stress condition, with the same draws scored at each support budget. All draws used the same source bank and input distribution. Below, NMSE uses 1,024 fresh queries per task.

| Composition and labels | Trained donor median NMSE | Matched random median NMSE | Unrelated trained median NMSE | Trained donor trials below 0.05 |
| --- | ---: | ---: | ---: | ---: |
| Pair, 32 labels | 0.00675 | 1.02782 | 1.07199 | 24/24 |
| Pair, 64 labels | 0.00546 | 0.93723 | 0.97103 | 24/24 |
| Triple, 32 labels | 0.00774 | 1.01738 | 1.05284 | 24/24 |
| Triple, 64 labels | 0.00687 | 0.94117 | 0.92134 | 24/24 |
| Saturating stress, 32 labels | 0.08163 | 0.89756 | 0.83034 | 2/16 |
| Saturating stress, 64 labels | 0.07129 | 0.85999 | 0.81878 | 3/16 |

The compiler beat matched random and unrelated banks on all 96 main trials. Exact group recovery was 43/48 at 32 labels and 48/48 at 64. Opus 5.5's Bayesian quadratic comparator was close for pairs and recovered all 24 pair donor groups at 32 labels, versus 19/24 for the primary compiler. The triple tasks contain a cubic interaction outside that comparator's supplied basis. With privileged oracle responses, the same multilinear head scored below 0.05 on just 3/16 and 4/16 saturating tasks. That comparison identifies a head limitation worth testing on new link groups.

The source prep and fit took 4.78 s on a GTX 1660 Ti, including both the relevant and unrelated trained banks. Across main trials, median warm construction was 9.15 ms and 12.30 ms at 32 and 64 labels. Median inference took 8.37 ms and 8.26 ms per 1,024 CPU queries. The six recorded exports took 89–181 ms to serialize in the original run. Their effective model sizes range from 206,086 to 309,131 values. This benchmark measures one synthetic task family and provides component timing. A ≥10× lifecycle improvement requires a matched-quality baseline deployment with all cost stages measured.

The six published TorchScript assets have optional debug records removed. Each model reproduced its recorded outputs and NMSE in an isolated Python process on 1,024 probes. [Export manifest](export_manifest.json) records the original and released model hashes and the unmodified probe hashes. [Raw rows](results.csv) · [Summary](summary.json) · [Source fit](source_fit.json)

## Replay the exported models

With Python, NumPy and PyTorch installed, run this command from the experiment directory. CPU replay works without CUDA.

```powershell
python replay.py
```

This verifies every bundled model and probe checksum, reruns the standalone CPU model and compares its predictions and NMSE to the manifest. The probe packages contain the actual clean query labels, recorded predictions and the support data used by the compiler. The replay script loads the executable model directly from its TorchScript artefact.

## Run on new inputs

Give a bundled or locally compiled model a NumPy array with shape `[n,8]`. The training and benchmark input domain was `[-1, 1]` in each coordinate.

```powershell
python replay.py --model models/pair_32.pt --inputs inputs.npy --output predictions.npy
```

## Compile from your support data

The donor bank is generated locally. Run source fitting first, then give the compiler `support.npz` with float arrays `x` of shape `[n,8]` and `y` of shape `[n]`. Use eight or more labeled observations per target. The supplied donors are useful when they encode the computation in the target task. Lower benchmark errors apply to the specified synthetic families and input distribution.

```powershell
python source.py
python compiler.py bank.pt support.npz custom.pt
python replay.py --model custom.pt --inputs inputs.npy --output predictions.npy
```

To compile using the exact support points from a bundled probe, for example, create the support file with this Python snippet.

```python
import numpy as np

with np.load("models/pair_32_probe.npz") as probe:
    np.savez("support.npz", x=probe["support_x"], y=probe["support_y"])
```

## Reproduce the scored run

```powershell
python benchmark.py --out fresh_run
```

`benchmark.py` generates source weights if no bank exists in its output directory, trains support-only comparators, scores every target method and exports six models. If you already trained a bank in the experiment directory, use the default output to reuse it. PyTorch uses CUDA when available for source training and ordinary MLP fitting. Kernel fits, the compiler and measured inference run on CPU with two threads. Tested with PyTorch 2.14.1+cu126 and NumPy 2.5.5. Re-run results may vary slightly across hardware or library versions.

- `PROTOCOL.md` documents the frozen splits, methods and metrics.
- `source_fit.json` records the probe NMSE per source, elapsed time and peak GPU allocation. Reported shared preparation and fitting includes the equally sized unrelated control bank.
- `results.csv` records one row per method, task draw and support budget. `fit_ms` includes support donor response time where applicable. The primary compiler's per-task construction also includes `materialize_ms`. `cpu_query_ms` includes query donor responses where applicable, and `export_ms` is the separate cost to create the TorchScript file.
- `summary.json` groups results by family and support budget. `main_32` and `main_64` combine the pair and triple targets. The two independent task draws per group share the same source bank and donor identities. The budgets are nested. The `exact_compiler` row has privileged access to exact source responses, with their evaluation time excluded. `support_mlp` reports per-task GPU fitting time averaged within independent batches of eight.
- `export_manifest.json` records provenance, active donor groups, file sizes, hashes and numerical reload results.
- `opus_bayes.py` and `opus_pursuit.py` contain independent Opus 5.5 NumPy quadratic comparators. The Bayesian submission had a malformed screening line, repaired to call the declared absolute-correlation helper in both branches.
