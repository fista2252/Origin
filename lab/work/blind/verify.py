"""Run the frozen, pair-held-out ORIGIN audit on CPU."""

import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = "1"

sys.dont_write_bytecode = True
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
COMPILER = HERE.parent / "compiler"
META = HERE.parent / "meta"
sys.path[:0] = [str(COMPILER), str(META)]

import bench
import compiler
import model
import run as meta


SEEDS = (719, 811, 947)
THRESHOLD = 0.01
POLYNOMIAL_CHECKPOINT = META / "polynomial_validation_upstream.pt"
MLP_CHECKPOINT = META / "validation_upstream.pt"
METHODS = ("compiler", "learned", "fixed", "ridge", "learned_mlp")


def prepare_cases():
    public = []
    private = {}
    for seed in SEEDS:
        for task in bench.tasks("fresh", seed):
            suffix = int(task["id"].rsplit("-", 1)[-1])
            noise_rng = np.random.default_rng(np.random.SeedSequence([715384, seed, suffix]))
            x, y, xt, yt = (task[key] for key in ("x", "y", "xt", "yt"))
            noisy = y + noise_rng.normal(0, 0.05 * y.std(), y.shape)
            conditions = [
                ("clean32", x, y, yt),
                ("clean8", x[:8], y[:8], yt),
                ("noise32", x, noisy, yt),
            ]
            if task["op"] == "sum":
                conditions.append(("sine32", x, np.sin(1.75 * y), np.sin(1.75 * yt)))
            for condition, probes, labels, reference in conditions:
                identifier = len(public)
                blocked = bool(np.max(np.abs(labels)) >= 1)
                for array in (probes, labels, xt):
                    array.setflags(write=False)
                public.append((identifier, probes, labels, xt))
                private[identifier] = (
                    condition, seed, task["id"], task["pair"],
                    "sine" if condition == "sine32" else task["op"], reference, blocked,
                )
    return public, private


@torch.inference_mode()
def run_meta(donor, gate, x, y, xt, mode):
    start = time.perf_counter_ns()
    head, intercept, link = meta.generate(donor, gate, x.copy(), y.copy(), mode)
    fit_ms = (time.perf_counter_ns() - start) / 1e6
    start = time.perf_counter_ns()
    q = torch.as_tensor(xt.copy(), dtype=torch.float32)
    prediction = meta.features(donor, q) @ head + intercept
    if link:
        prediction = prediction.tanh()
    prediction = prediction.numpy()
    query_ms = (time.perf_counter_ns() - start) / 1e6
    return prediction, fit_ms, query_ms, "tanh" if link else "identity", ""


def run_compiler(bank, x, y, xt):
    start = time.perf_counter_ns()
    compiled, (pair, operation) = compiler.compile_task(bank, x, y)
    fit_ms = (time.perf_counter_ns() - start) / 1e6
    start = time.perf_counter_ns()
    prediction = model.predict(compiled, xt)
    query_ms = (time.perf_counter_ns() - start) / 1e6
    return prediction, fit_ms, query_ms, operation, "-".join(map(str, pair))


def predict_cases(cases, bank, polynomial, neural):
    records = []
    prediction_hash = hashlib.sha256()
    for identifier, x, y, xt in cases:
        # Rotate ordering between episodes so cold/warm placement does not favor one method.
        offset = identifier % len(METHODS)
        for method in METHODS[offset:] + METHODS[:offset]:
            if method == "compiler":
                result = run_compiler(bank, x, y, xt)
            elif method == "learned_mlp":
                result = run_meta(*neural, x, y, xt, "learned")
            else:
                result = run_meta(*polynomial, x, y, xt, method)
            pred = result[0]
            assert pred.shape == (1024, 1) and np.isfinite(pred).all()
            prediction_hash.update(f"{identifier}:{method}:".encode())
            prediction_hash.update(pred.astype("<f8").tobytes())
            records.append((identifier, method, *result))
    return records, prediction_hash.hexdigest()


def score(predictions, private):
    rows = []
    for identifier, method, prediction, fit, query, operation, pair in predictions:
        condition, seed, task, actual_pair, actual_operation, reference, blocked = private[identifier]
        error = bench.nmse(prediction, reference)
        rows.append(dict(
            condition=condition, seed=seed, task=task, method=method,
            operation=actual_operation, pair="-".join(map(str, actual_pair)),
            emitted_operation=operation, emitted_pair=pair, tanh_link_ineligible=blocked,
            nmse=error, passed=error <= THRESHOLD, fit_ms=fit, query_ms=query,
        ))
    return rows


def metrics(rows):
    error = np.array([r["nmse"] for r in rows])
    return dict(
        n=len(rows), passed=int(np.sum(error <= THRESHOLD)),
        mean_nmse=float(error.mean()), median_nmse=float(np.median(error)),
        max_nmse=float(error.max()),
        median_fit_ms=float(np.median([r["fit_ms"] for r in rows])),
        median_query_ms=float(np.median([r["query_ms"] for r in rows])),
    )


def aggregate(rows):
    result = {}
    for condition in ("clean32", "clean8", "noise32", "sine32"):
        result[condition] = {}
        for method in METHODS:
            subset = [r for r in rows if r["condition"] == condition and r["method"] == method]
            result[condition][method] = metrics(subset)
            result[condition][method]["by_operation"] = {
                op: metrics([r for r in subset if r["operation"] == op])
                for op in sorted({r["operation"] for r in subset})
            }
    return result


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    files = (
        COMPILER / "bench.py", COMPILER / "compiler.py", COMPILER / "model.py",
        META / "run.py", META / "inference.py", POLYNOMIAL_CHECKPOINT, MLP_CHECKPOINT,
        HERE / "protocol.md", HERE / "verify.py",
    )
    digests = {
        str(path.relative_to(HERE.parent)).replace(os.sep, "/"):
        hashlib.sha256(path.read_bytes()).hexdigest() for path in files
    }
    start = time.perf_counter()
    bank = compiler.fit_donors(bench.primitives)
    bank_seconds = time.perf_counter() - start
    donor, gate, polynomial_training = meta.load_generator(POLYNOMIAL_CHECKPOINT)
    neural_donor, neural_gate, neural_training = meta.load_generator(MLP_CHECKPOINT)
    np.testing.assert_array_equal(bank["powers"], donor.powers.numpy())
    np.testing.assert_array_equal(
        bank["donor_weights"].astype(np.float32), donor.donor_weights.numpy()
    )
    public, private = prepare_cases()
    for pair in bench.FRESH_PAIRS:
        assert pair not in bench.TRAIN_PAIRS + bench.TEST_PAIRS + bench.VALIDATION_PAIRS
    # The predictor only receives x, support y and query x. Private targets are only scored below.
    start = time.perf_counter()
    predictions, prediction_sha256 = predict_cases(
        public, bank, (donor, gate), (neural_donor, neural_gate)
    )
    prediction_seconds = time.perf_counter() - start
    print(f"Predictions complete, SHA-256 {prediction_sha256}", flush=True)
    rows = score(predictions, private)
    with (HERE / "rows.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    result = dict(
        seeds=SEEDS, fresh_pairs=bench.FRESH_PAIRS, threshold=THRESHOLD, corpus_cases=len(public),
        prediction_sha256=prediction_sha256, source_sha256=digests,
        polynomial_bank_fit_seconds_cpu=bank_seconds, prediction_seconds_cpu=prediction_seconds,
        bank_sites=12**4, bank_primitive_labels=12**4 * 8,
        polynomial_bank_shape=bank["donor_weights"].shape,
        bank_zeros=int((bank["donor_weights"] == 0).sum()),
        bank_max_coefficient_abs_delta=float(
            np.max(np.abs(bank["donor_weights"] - donor.donor_weights.numpy()))
        ),
        bank_matches_after_float32_cast=True, polynomial_training=polynomial_training,
        neural_training=neural_training, numpy_version=np.__version__, torch_version=torch.__version__,
        torch_cpu_threads=torch.get_num_threads(),
        noisy_tanh_link_ineligible=sum(
            row["tanh_link_ineligible"] for row in rows
            if row["method"] == "compiler" and row["condition"] == "noise32"
            and row["operation"] == "tanh"
        ),
        results=aggregate(rows),
    )
    (HERE / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for condition, methods in result["results"].items():
        for method, entry in methods.items():
            print(
                f"{condition:7} {method:12} {entry['passed']:2}/{entry['n']:2} "
                f"{entry['mean_nmse']:.7f} "
                f"{entry['median_fit_ms']:.3f} + {entry['median_query_ms']:.3f} ms"
            )


if __name__ == "__main__":
    main()
