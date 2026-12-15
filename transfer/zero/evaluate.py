"""Verify the frozen digit compiler and its synthetic-codebook comparator."""

import argparse
import io
import json
import subprocess
import sys
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from build import HERE, compile_group
from opus_head import compile_head as compile_opus_head
from predict import score


def binary_metrics(truth, prediction):
    return {
        "accuracy": float((truth == prediction).mean()),
        "balanced_accuracy": float((prediction[truth].mean() + (~prediction[~truth]).mean()) / 2),
    }


def distribution(values):
    minimum, q05, median, q95, maximum = np.quantile(values, [0, 0.05, 0.5, 0.95, 1])
    return dict(min=minimum, p05=q05, median=median, p95=q95, max=maximum, mean=np.mean(values))


def group_summary(results):
    return {
        "group_count": len(results),
        "accuracy": distribution([group["accuracy"] for group in results]),
        "balanced_accuracy": distribution([group["balanced_accuracy"] for group in results]),
        "worst_balanced_accuracy_positive_groups": [
            group["positive"]
            for group in results
            if group["balanced_accuracy"] == min(row["balanced_accuracy"] for row in results)
        ],
    }


def check_independent_reload(folder, compiled_path, pixels, margins):
    isolated = folder / "runtime"
    isolated.mkdir()
    runtime = isolated / "predict.py"
    model = isolated / "classifier.npz"
    data = isolated / "pixels.npy"
    copyfile(HERE / "predict.py", runtime)
    copyfile(compiled_path, model)
    np.save(data, pixels)
    output = subprocess.check_output(
        [sys.executable, "-I", str(runtime), "--model", str(model), "--input", str(data)],
        cwd=isolated,
        text=True,
    )
    reloaded = np.loadtxt(io.StringIO(output), delimiter=",", skiprows=1)
    np.testing.assert_array_equal(reloaded[:, 0], margins >= 0)
    np.testing.assert_array_equal(reloaded[:, 1], margins)
    return len(reloaded)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=HERE / "evaluation.json")
    args = parser.parse_args()
    source_path = HERE / "source.npz"
    all_rows = np.loadtxt(args.data, delimiter=",", dtype=np.float32)
    rows = all_rows[np.load(HERE / "test_rows.npy", allow_pickle=False)]
    pixels, labels = rows[:, :64], rows[:, 64].astype(int)
    with np.load(source_path, allow_pickle=False) as source:
        codes = source["codes"]
        features = pixels / 16
        for layer in range(2):
            features = np.maximum(features @ source[f"w{layer}"] + source[f"b{layer}"], 0)
        logits = features @ source["w2"] + source["b2"]
    scores = logits @ (2 * codes - 1).T
    partitions = {frozenset(np.flatnonzero(column)) for column in codes.T}
    known = partitions | {frozenset(range(len(codes))) - group for group in partitions}
    prior_results = json.loads((HERE / "metrics.json").read_text(encoding="utf-8"))
    groups = {tuple(group["positive"]): name for name, group in prior_results["groups"].items()}
    results = {True: [], False: []}
    opus = {}
    max_error = 0
    mismatches = 0
    reload_rows = 0
    compile_ms, score_ms, model_bytes = [], [], []
    with TemporaryDirectory() as temporary:
        folder = Path(temporary)
        compiled = folder / "model.npz"
        for mask in range(1, (1 << len(codes)) - 1):
            positive = tuple(digit for digit in range(len(codes)) if mask & (1 << digit))
            negative = [digit for digit in range(len(codes)) if digit not in positive]
            start = perf_counter()
            compile_group(source_path, positive, compiled)
            compile_ms.append(1000 * (perf_counter() - start))
            model_bytes.append(compiled.stat().st_size)
            start = perf_counter()
            margins = score(compiled, pixels)
            score_ms.append(1000 * (perf_counter() - start))
            expected = scores[:, positive].max(axis=1) - scores[:, negative].max(axis=1)
            max_error = max(max_error, float(np.max(np.abs(margins - expected))))
            mismatches += int(np.count_nonzero((margins >= 0) != (expected >= 0)))
            truth = np.isin(labels, positive)
            measured = binary_metrics(truth, margins >= 0)
            results[frozenset(positive) in known].append({"positive": positive, **measured})
            if positive in groups:
                name = groups[positive]
                for metric, value in measured.items():
                    np.testing.assert_allclose(value, prior_results["groups"][name]["compiled"][metric])
                start = perf_counter()
                w0, b0, w1, b1 = compile_opus_head(codes, positive)
                opus_ms = 1000 * (perf_counter() - start)
                opus_margin = (np.maximum(logits @ w0 + b0, 0) @ w1 + b1).ravel()
                opus[name] = {
                    "positive": positive,
                    "compiled": measured,
                    "opus": binary_metrics(truth, opus_margin >= 0),
                    "opus_synthetic_head_compile_ms": opus_ms,
                    "opus_head_parameters": int(w0.size + b0.size + w1.size + b1.size),
                }
                if name == "primes":
                    reload_rows = check_independent_reload(folder, compiled, pixels, margins)
    assert reload_rows == len(rows)
    assert mismatches == 0 and max_error < 0.0001
    summary = {
        "held_out_images": len(rows),
        "binary_membership_groups": sum(map(len, results.values())),
        "auxiliary_partitions_and_complements": group_summary(results[True]),
        "other_partitions": group_summary(results[False]),
        "all_groups": group_summary(results[True] + results[False]),
        "max_absolute_margin_error": max_error,
        "sign_mismatches": mismatches,
        "independent_cli_reload_identical_rows": reload_rows,
        "compile_file_ms": distribution(compile_ms),
        "load_and_score_batch_ms": distribution(score_ms),
        "compiled_file_bytes": distribution(model_bytes),
        "opus_comparator": opus,
    }
    args.out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Evaluated {summary['binary_membership_groups']} groups across {len(rows)} held-out images")


if __name__ == "__main__":
    main()
