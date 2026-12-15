# Reproduce ORIGIN

Run software checks to validate implementation behavior, replay released models to verify the artifacts, and use the linked protocols for fresh benchmark runs. Several historical scripts write results in place. Use a fresh copy for reruns.

## Automated checks

The [CPU checks workflow](https://github.com/fista2252/Origin/actions/workflows/ci.yml) runs software tests, numerical smoke checks, and published model replays on pushes and pull requests to main. It uses Python 3.11 on a Linux CPU runner. It does not rerun the full research benchmarks or verify scientific generalization. Inspect the workflow logs for exact installed dependency versions and failures.

## Original experiments and Function Lab

Use Python 3.11–3.13 with compatible PyTorch, NumPy, SciPy, and scikit-learn. CPU works for the small pilots and test suites. Install a compatible CUDA PyTorch build separately if rerunning the GPU studies.

```sh
python -m pip install -r requirements.txt
python run_tests.py
```

See [historical validation](../VALIDATION.md) for the original seven-suite run. To analyze the already recorded vision replication, run `python analyze_rep.py` from `experiments/01_gpu_weight_generation`. Its [report](../experiments/01_gpu_weight_generation/REPORT.md) gives study commands. The original replication shell script refers to a Windows virtual-environment interpreter and needs adjustment on other installations.

For the Function Lab, run from `experiments/08_function_lab`:

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python run.py
python extension.py
```

The main and extension scripts regenerate the [Function Lab](../experiments/08_function_lab/README.md) numeric results. The original studies retain code, tests, and numerical results. Their historical logs and regenerable checkpoints were excluded from the archive. [Provenance](../PROVENANCE.json)

## Standalone lab replays

From `lab/`, install NumPy and run the scalar replay:

```sh
python -m pip install numpy
python -B demo.py
python -I work/compiler/model.py work/compiler/test/example_weights.npz work/compiler/test/example_inputs.npy compiler_predictions.npy
```

`demo.py` verifies every prediction and recomputes the mixed-wave score against the bundled targets. Install PyTorch for image, language, and motion exports. Motion preview rendering also needs Pillow.

```sh
python -m pip install torch pillow
python -I work/generation/generate.py work/generation/confirmed/weights/digit8_styleE.pt generated_samples --count 3 --seed 1206
python work/language/hybrid.py --predict work/language/fresh/austen_hybrid.npz --prompt "She went to the "
python work/video/video.py work/video/results/weights/digit2_styleA_orbit.pt clips.npy --count 3 --seed 961
```

The full scalar solver benchmarks also need SciPy. The [lab results and bundle map](../lab/ORIGIN_results.md) link to each lane's reproduction instructions and raw evidence. The [model catalog](MODELS.md) summarizes I/O contracts, and [export checksums](../lab/EXPORTS.json) map measured TorchScript files to the packaged versions.

## Portable generator

From `generator/` with Python 3.10 or newer:

```sh
python -m pip install -r requirements.txt
python -m unittest -v test_cli
python -B core_test.py
python models/digits/model.py --data benchmarks/digits_blind.csv --out digits_predictions.csv
python models/airfoil/model.py --data benchmarks/airfoil_blind.csv --out airfoil_predictions.csv
```

For the paired real-data benchmark and transfer evaluations, run:

```sh
python evaluate_real.py --prepare
python evaluate_real.py --paired
python evaluate_real.py --baselines-only
python evaluate_real.py --transfer-only
python reuse.py
python reuse.py --followup
```

The baseline-only run requires PyTorch. Expect timing differences across systems. [Split manifest and source hashes](../generator/benchmarks/splits.json) · [Timing protocol](../generator/REAL_RESULTS.md) · [Donor evaluation and controls](../generator/REUSE.md)

## Digit transfer bundle

From `transfer/`, install NumPy and use these commands to replay a recorded export, build a new classifier, or repeat the subset sweep. Use a fresh run directory name when rebuilding.

```sh
python -m pip install numpy
python zero/predict.py --model proof/primes/model.npz --input proof/primes/evaluation.npy
python transfer.py zero --positive 2,3,5,7 --out runs/primes
python zero/evaluate.py --data data/digits.csv.gz --out zero_repeat.json
```

Install the full requirements for the few-shot paths.

```sh
python -m pip install -r requirements.txt
python fewshot/generate.py predict --model proof/reconstruction/model.pt --input proof/reconstruction/evaluation.csv --output reconstruction_reloaded.csv
python transfer.py few --classes 5,7,9 --shots 3 --method reconstruction --out runs/reconstruction
python fewshot/followup.py --data data/digits.csv.gz --splits data/splits.json --output-dir reconstruction_repeat
```

Compare reloaded predictions with the score files in the [recorded examples](../transfer/proof/README.md). See the [transfer guide](../transfer/README.md) for inputs, dataset attribution, and checksums.

## 103k-donor compiler

From `experiments/09_donor_compiler/`, load the six published models independently and verify their outputs and digests. Replay is CPU-only. Use a new directory for a scored rerun.

```sh
python -m pip install -r requirements.txt
python replay.py
python benchmark.py --out fresh_run
```

When called without an existing bank in the output directory, the benchmark refits the independently trained donors. Generation and timings can vary with hardware and PyTorch. The replay compares all six published models on their frozen query probes. [Inputs, compiler usage and run record](../experiments/09_donor_compiler/README.md)
