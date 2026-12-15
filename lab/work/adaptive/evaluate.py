"""Compare a frozen compiler with adaptive scalar links on held-out pairs."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = "2"
sys.dont_write_bytecode = True

import numpy as np

from adaptive_compiler import compile_task
import adaptive_model
import bench
import compiler
import model


HERE = Path(__file__).resolve().parent
DEVELOPMENT_SEEDS = (719, 811, 947)
CONFIRMATION_SEEDS = (1601, 1607, 1613)
THRESHOLD = 0.01
CONDITIONS = ("clean32", "clean8", "noise32", "sine32", "wave32")
METHODS = {
    "compiler": (compiler.compile_task, model.predict),
    "adaptive": (compile_task, adaptive_model.predict),
}


def file_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare_cases(seeds, development):
    public, private = [], []
    for seed in seeds:
        for task in bench.tasks("fresh", seed):
            suffix = int(task["id"].rsplit("-", 1)[-1])
            x, y, xt, yt = (task[key] for key in ("x", "y", "xt", "yt"))
            noise_rng = np.random.default_rng(np.random.SeedSequence([715384, seed, suffix]))
            noisy = y + noise_rng.normal(0, 0.05 * y.std(), y.shape)
            cases = [("clean32", x, y, yt), ("clean8", x[:8], y[:8], yt),
                     ("noise32", x, noisy, yt)]
            frequencies = {}
            if task["op"] == "sum":
                wave_rng = np.random.default_rng(np.random.SeedSequence([431612, seed, suffix]))
                frequency = 1.75 if development else wave_rng.uniform(0.85, 2.85)
                cases.append(("sine32", x, np.sin(frequency * y), np.sin(frequency * yt)))
                frequencies["sine32"] = frequency
                if not development:
                    frequency = wave_rng.uniform(0.85, 2.55)
                    amplitude, phase = wave_rng.uniform(0.15, 0.4), wave_rng.uniform(-np.pi, np.pi)
                    def wave(z):
                        theta = frequency * z
                        return np.sin(theta) + amplitude * np.cos(2 * theta + phase)
                    cases.append(("wave32", x, wave(y), wave(yt)))
                    frequencies["wave32"] = frequency
            for condition, probes, labels, targets in cases:
                for array in (probes, labels, xt):
                    array.setflags(write=False)
                identifier = len(public)
                public.append((identifier, probes, labels, xt))
                private.append((condition, seed, task["id"], task["pair"], task["op"],
                                targets, frequencies.get(condition)))
    return public, private


def predict_cases(public, bank):
    records = []
    digest = hashlib.sha256()
    for identifier, probes, labels, inputs in public:
        methods = tuple(METHODS) if identifier % 2 == 0 else tuple(reversed(METHODS))
        for method in methods:
            fit, predict = METHODS[method]
            started = time.perf_counter_ns()
            weights, (pair, operation) = fit(bank, probes, labels)
            fit_ms = (time.perf_counter_ns() - started) / 1e6
            started = time.perf_counter_ns()
            prediction = predict(weights, inputs)
            inference_ms = (time.perf_counter_ns() - started) / 1e6
            assert prediction.shape == (1024, 1) and np.all(np.isfinite(prediction))
            digest.update(f"{identifier}:{method}:".encode())
            digest.update(prediction.astype("<f8").tobytes())
            records.append((identifier, method, prediction, fit_ms, inference_ms, pair,
                            operation, weights if method == "adaptive" else None))
    return records, digest.hexdigest()


def score(records, private):
    rows = []
    for identifier, method, prediction, fit_ms, inference_ms, pair, op, _ in records:
        condition, seed, task, actual_pair, actual_op, targets, frequency = private[identifier]
        if condition in ("sine32", "wave32"):
            actual_op = condition[:-2]
        error = bench.nmse(prediction, targets)
        rows.append(dict(identifier=identifier, condition=condition, seed=seed, task=task,
                         actual_pair="-".join(map(str, actual_pair)), actual_op=actual_op,
                         frequency=frequency, method=method, nmse=error, passed=error <= THRESHOLD,
                         fit_ms=fit_ms, inference_ms=inference_ms,
                         emitted_pair="-".join(map(str, pair)), emitted_operation=op))
    return rows


def aggregate(rows):
    def statistics(subset):
        error = np.array([row["nmse"] for row in subset])
        generation = np.array([row["fit_ms"] for row in subset])
        inference = np.array([row["inference_ms"] for row in subset])
        return dict(n=len(subset), passed=int(np.sum(error <= THRESHOLD)),
                    pass_fraction=float(np.mean(error <= THRESHOLD)),
                    mean_nmse=float(error.mean()), median_nmse=float(np.median(error)),
                    max_nmse=float(error.max()), mean_fit_ms=float(generation.mean()),
                    median_fit_ms=float(np.median(generation)),
                    mean_inference_ms=float(inference.mean()),
                    median_inference_ms=float(np.median(inference)))
    groups = {}
    for condition in CONDITIONS:
        for method in METHODS:
            subset = [row for row in rows if row["condition"] == condition and row["method"] == method]
            if not subset:
                continue
            groups.setdefault(condition, {})[method] = statistics(subset) | {
                "by_operation": {op: statistics([row for row in subset if row["actual_op"] == op])
                                 for op in sorted({row["actual_op"] for row in subset})}
            }
    return groups


def standalone(records, public, private):
    directory = HERE / "standalone"
    directory.mkdir(exist_ok=True)
    chosen = next(record for record in records if record[1] == "adaptive"
                  and private[record[0]][0] == "wave32"
                  and bench.nmse(record[2], private[record[0]][5]) <= THRESHOLD)
    identifier, _, expected, _, _, _, operation, weights = chosen
    assert operation == "fourier"
    weights_path, inputs_path, output_path = (
        directory / name for name in ("weights.npz", "inputs.npy", "predictions.npy")
    )
    np.savez_compressed(weights_path, **weights)
    np.save(inputs_path, public[identifier][3])
    np.testing.assert_array_equal(adaptive_model.predict(adaptive_model.load(weights_path),
                                                         public[identifier][3]), expected)
    shutil.copyfile(HERE / "adaptive_model.py", directory / "adaptive_model.py")
    subprocess.run([sys.executable, "-I", "adaptive_model.py", "weights.npz", "inputs.npy",
                    "predictions.npy"], cwd=directory, check=True)
    actual = np.load(output_path, allow_pickle=False)
    np.testing.assert_array_equal(actual, expected)
    archive = shutil.make_archive(str(HERE / "standalone_example"), "zip", directory)
    return dict(task=private[identifier][2], condition=private[identifier][0],
                nmse=bench.nmse(actual, private[identifier][5]), payload_bytes=weights_path.stat().st_size,
                learned_numeric_coefficients=weights["donor_weights"].size + weights["head"].size,
                bit_identical=True, archive_sha256=file_digest(Path(archive)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", action="store_true")
    options = parser.parse_args()
    seeds = DEVELOPMENT_SEEDS if options.development else CONFIRMATION_SEEDS
    started = time.perf_counter()
    bank = compiler.fit_donors(bench.primitives)
    bank_seconds = time.perf_counter() - started
    assert all(pair not in bench.TRAIN_PAIRS + bench.TEST_PAIRS + bench.VALIDATION_PAIRS
               for pair in bench.FRESH_PAIRS)
    sources = [HERE / name for name in ("adaptive_compiler.py", "adaptive_model.py", "evaluate.py")]
    sources += [HERE.parent / "compiler" / name for name in ("bench.py", "compiler.py", "model.py")]
    hashes = {path.relative_to(HERE.parent).as_posix(): file_digest(path) for path in sources}
    if not options.development:
        expected = json.loads((HERE / "frozen.json").read_text(encoding="utf-8-sig"))
        assert expected == hashes, "Source files changed since the confirmation freeze"
    public, private = prepare_cases(seeds, options.development)
    started = time.perf_counter()
    records, digest = predict_cases(public, bank)
    elapsed = time.perf_counter() - started
    print(f"Predictions frozen with SHA-256 {digest}", flush=True)
    rows = score(records, private)
    results = aggregate(rows)
    if options.development:
        prefix = "development_"
        replay = None
    else:
        prefix = ""
        replay = standalone(records, public, private)
    with (HERE / (prefix + "rows.csv")).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    report = dict(seeds=seeds, fresh_pairs=bench.FRESH_PAIRS, threshold=THRESHOLD, cases=len(public),
                  threads=2, numpy=np.__version__, bank_seconds=bank_seconds,
                  prediction_seconds=elapsed, prediction_sha256=digest, source_sha256=hashes,
                  results=results, standalone=replay)
    (HERE / (prefix + "summary.json")).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for condition, methods in results.items():
        for method, stats in methods.items():
            print(f"{condition:8} {method:8} {stats['passed']:2}/{stats['n']:2} "
                  f"mean {stats['mean_nmse']:.6f} median {stats['median_nmse']:.6f} "
                  f"build {stats['median_fit_ms']:.3f} ms infer {stats['median_inference_ms']:.3f} ms")


if __name__ == "__main__":
    main()
