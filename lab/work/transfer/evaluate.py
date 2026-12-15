"""Confirm transfer to a new donor bank and unseen scalar-link targets."""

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

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "adaptive"), str(HERE.parent / "compiler")]

import adaptive_compiler
import adaptive_model
import compiler
import transfer_model
import transfer_solver

PILOT_SEEDS = (23603, 23609)
TEST_SEEDS = (28403, 28409, 28411)
PILOT_PAIRS = ((0, 2), (1, 6), (2, 4), (5, 7))
TEST_PAIRS = ((0, 1), (0, 3), (0, 7), (1, 2), (1, 5), (2, 7), (3, 4), (4, 6))
PILOT_TRIPLES = ((0, 1, 2), (1, 4, 6), (0, 3, 5), (2, 4, 7))
TEST_TRIPLES = ((0, 1, 4), (0, 2, 6), (0, 5, 7), (1, 2, 3),
                (1, 5, 6), (2, 5, 7), (3, 4, 6), (3, 6, 7))
LIMIT = 0.01
METHODS = {
    "frozen": (adaptive_compiler.compile_task, adaptive_model.predict),
    "sparse_index": (transfer_solver.compile_task, transfer_model.predict),
    "input_rbf": (transfer_solver.radial_fit, transfer_model.predict),
}


def source_functions(x):
    a, b, c, d = np.asarray(x).T
    return np.column_stack((
        1.15 * a * b - 0.7 * d + 0.45 * c * c * b + 0.2 * a * d,
        np.log1p(0.35 * (a + 0.9 * d + 0.45 * b * c) ** 2) + 0.42 * b - 0.52 * c * d,
        np.sin(1.05 * b + a * c - 0.6 * d) + 0.35 * (b * d - c * c),
        0.9 * a * c * d + 0.8 * b * c + 0.3 * a - 0.5 * d ** 2,
        np.exp(0.48 * c - 0.38 * a * d + 0.2 * b * b) - 0.45 * a + 0.3 * b * d,
        (0.75 * a + 0.72 * b * d) / (1 + 0.26 * b ** 2 + 0.35 * c ** 2) + 0.4 * c * d,
        np.sqrt(1.1 + 0.55 * a + 0.22 * b * c) + 0.65 * c - 0.55 * a * b * d,
        1.1 * a * a * d - 0.8 * b * d + 0.46 * b * c + 0.4 * c + 0.22 * a,
    ))


reference = source_functions(np.random.default_rng(19301).uniform(-1, 1, (32768, 4)))
CENTER, SCALE = reference.mean(axis=0), reference.std(axis=0)
del reference


def sources(x):
    return (source_functions(x) - CENTER) / SCALE


def link(name, index):
    if name == "sum":
        return index
    if name == "sine":
        return np.sin(index)
    if name == "tanh":
        return np.tanh(index)
    if name == "arctan":
        return 2 / np.pi * np.arctan(index)
    if name == "softsign":
        return index / (1 + np.abs(index))
    if name == "bump":
        negative = -np.square(index)
        return np.exp(negative) * (1 + 0.18 * index)
    if name == "asymmetric":
        return np.logaddexp(0, index) - np.logaddexp(0, -0.5 * index)
    if name == "lorentz":
        return 1 / (1 + index ** 2)
    raise ValueError(name)


def tasks(pilot):
    seeds, pairs, triples = (
        (PILOT_SEEDS, PILOT_PAIRS, PILOT_TRIPLES)
        if pilot else (TEST_SEEDS, TEST_PAIRS, TEST_TRIPLES)
    )
    conditions = (("pair_sum", "sum", pairs), ("pair_sine", "sine", pairs),
                  ("triple_tanh", "tanh", triples))
    if pilot:
        conditions += (("pair_asymmetric", "asymmetric", pairs),
                       ("pair_lorentz", "lorentz", pairs), ("triple_asymmetric", "asymmetric", triples))
    else:
        conditions += (("pair_arctan", "arctan", pairs), ("pair_softsign", "softsign", pairs),
                       ("pair_bump", "bump", pairs), ("triple_arctan", "arctan", triples))
    public, private = [], []
    for condition_index, (name, operation, groups) in enumerate(conditions):
        for seed in seeds:
            for group_index, group in enumerate(groups):
                rng = np.random.default_rng(np.random.SeedSequence([seed, condition_index, group_index]))
                x = rng.uniform(-1, 1, (32, 4))
                query = rng.uniform(-1, 1, (1024, 4))
                coefficients = rng.uniform(0.75, 1.55, len(group)) * rng.choice((-1.0, 1.0), len(group))
                bias = rng.uniform(-0.35, 0.35)
                y = link(operation, sources(x)[:, group] @ coefficients + bias)[:, None]
                for array in (x, y, query):
                    array.setflags(write=False)
                identifier = len(public)
                public.append((identifier, x, y, query))
                private.append((name, seed, group, operation, coefficients, bias))
    return public, private


def inference(public, bank):
    records = []
    digest = hashlib.sha256()
    for identifier, x, y, query in public:
        names = tuple(METHODS)
        rotation = identifier % len(names)
        for method in names[rotation:] + names[:rotation]:
            fit, predict = METHODS[method]
            started = time.perf_counter_ns()
            weights, (group, operation) = fit(bank, x, y)
            fit_ms = (time.perf_counter_ns() - started) / 1e6
            started = time.perf_counter_ns()
            prediction = predict(weights, query)
            infer_ms = (time.perf_counter_ns() - started) / 1e6
            assert prediction.shape == (1024, 1) and np.all(np.isfinite(prediction))
            support_error = nmse(predict(weights, x), y)
            digest.update(f"{identifier}:{method}:".encode())
            digest.update(prediction.astype("<f8").tobytes())
            records.append((identifier, method, prediction, fit_ms, infer_ms, support_error,
                            group, operation, weights))
    return records, digest.hexdigest()


def nmse(prediction, labels):
    return float(np.square(prediction - labels).mean() / max(labels.var(), 1e-12))


def score(records, public, private):
    rows = []
    targets = []
    for (_, _, _, query), (_, _, group, operation, coefficients, bias) in zip(public, private):
        targets.append(link(operation, sources(query)[:, group] @ coefficients + bias)[:, None])
    for identifier, method, prediction, fit_ms, infer_ms, support_error, group, op, _ in records:
        condition, seed, actual, operation, coefficients, bias = private[identifier]
        error = nmse(prediction, targets[identifier])
        rows.append(dict(id=identifier, condition=condition, seed=seed, method=method,
                         true_group="-".join(map(str, actual)), true_link=operation,
                         true_coefficients=" ".join(map(str, coefficients)), true_bias=bias,
                         inferred_group="-".join(map(str, group)), inferred_link=op,
                         exact_group=group == actual, pass_1pct=error <= LIMIT, nmse=error,
                         support_nmse=support_error, fit_ms=fit_ms, infer_ms=infer_ms))
    return rows, targets


def statistics(rows):
    errors = np.array([row["nmse"] for row in rows])
    return dict(n=len(rows), n_distinct_groups=len({row["true_group"] for row in rows}),
                passed=int(np.count_nonzero(errors <= LIMIT)), exact_groups=sum(row["exact_group"] for row in rows),
                mean_nmse=errors.mean(), median_nmse=np.median(errors), max_nmse=errors.max(),
                median_support_nmse=np.median([row["support_nmse"] for row in rows]),
                median_fit_ms=np.median([row["fit_ms"] for row in rows]),
                median_infer_ms=np.median([row["infer_ms"] for row in rows]))


def source_hashes():
    sources = [HERE / name for name in ("evaluate.py", "transfer_solver.py", "transfer_model.py")]
    for location, names in (("adaptive", ("adaptive_compiler.py", "adaptive_model.py")),
                            ("compiler", ("compiler.py", "model.py"))):
        sources += [HERE.parent / location / name for name in names]
    return {path.relative_to(HERE.parent).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sources}


def replay_cases(records, public, private, targets):
    directory = HERE / "standalone"
    directory.mkdir(exist_ok=True)
    shutil.copyfile(HERE / "transfer_model.py", directory / "transfer_model.py")
    result = {}
    for condition in ("pair_arctan", "triple_arctan"):
        # Fixed first episode in each condition, regardless of query score.
        identifier = next(i for i, item in enumerate(private) if item[0] == condition)
        record = next(item for item in records if item[:2] == (identifier, "sparse_index"))
        weights, prediction = record[-1], record[2]
        prefix = f"{condition}_"
        filenames = [prefix + name for name in ("weights.npz", "inputs.npy", "predictions.npy")]
        weights_path, inputs_path, prediction_path = [directory / name for name in filenames]
        np.savez_compressed(weights_path, **weights)
        np.save(inputs_path, public[identifier][3])
        np.testing.assert_array_equal(transfer_model.predict(transfer_model.load(weights_path),
                                                            public[identifier][3]), prediction)
        subprocess.run([sys.executable, "-I", "transfer_model.py", *filenames],
                       cwd=directory, check=True)
        replay = np.load(prediction_path, allow_pickle=False)
        np.testing.assert_array_equal(replay, prediction)
        result[condition] = dict(id=identifier, operation=record[-2], group=tuple(map(int, record[-3])),
                                 nmse=nmse(replay, targets[identifier]), bytes=weights_path.stat().st_size,
                                 coefficients=int(weights["head"].size + weights["donor_weights"].size),
                                 bit_identical=True)
    shutil.make_archive(str(HERE / "standalone_example"), "zip", directory)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    frozen_path = HERE / "frozen.json"
    hashes = source_hashes()
    shared_hashes = json.loads((HERE.parent / "adaptive" / "frozen.json").read_text(encoding="utf-8-sig"))
    assert all(shared_hashes[path] == digest for path, digest in hashes.items() if not path.startswith("transfer/"))
    if args.freeze:
        with frozen_path.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(hashes, indent=2) + "\n")
        return
    if not args.pilot:
        assert json.loads(frozen_path.read_text(encoding="utf-8")) == hashes
    assert not set(PILOT_PAIRS).intersection(TEST_PAIRS)
    assert not set(PILOT_TRIPLES).intersection(TEST_TRIPLES)
    started = time.perf_counter()
    bank = compiler.fit_donors(sources, degree=12, threshold=0.00015)
    bank_seconds = time.perf_counter() - started
    donor_holdout_x = np.random.default_rng(20663).uniform(-1, 1, (4096, 4))
    expected = sources(donor_holdout_x)
    donor_error = [nmse(prediction, target) for prediction, target in
                   zip(compiler.donor_values(bank, donor_holdout_x).T, expected.T)]
    public, private = tasks(args.pilot)
    started = time.perf_counter()
    predictions, digest = inference(public, bank)
    prediction_seconds = time.perf_counter() - started
    print(f"Predictions fixed with SHA-256 {digest}", flush=True)
    rows, targets = score(predictions, public, private)
    results = {condition: {method: statistics([row for row in rows if row["condition"] == condition
                                               and row["method"] == method]) for method in METHODS}
               for condition in dict.fromkeys(row["condition"] for row in rows)}
    prefix = "pilot_" if args.pilot else ""
    replay = None if args.pilot else replay_cases(predictions, public, private, targets)
    report = dict(seeds=PILOT_SEEDS if args.pilot else TEST_SEEDS, threshold=LIMIT, cases=len(public),
                  threads=2, numpy=np.__version__, bank_train_observations_per_donor=14**4,
                  donor_validation_inputs=4096, donor_holdout_nmse=donor_error,
                  fit_donor_total_seconds=bank_seconds, prediction_seconds=prediction_seconds,
                  source_hashes=hashes, prediction_sha256=digest, results=results, standalone=replay)
    with (HERE / f"{prefix}rows.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (HERE / f"{prefix}summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for condition, methods in results.items():
        for method, stats in methods.items():
            print(f"{condition:18} {method:12} {stats['passed']:2}/{stats['n']:2} "
                  f"median {stats['median_nmse']:.5f} exact {stats['exact_groups']:2} "
                  f"build {stats['median_fit_ms']:.2f} ms")


if __name__ == "__main__":
    main()
