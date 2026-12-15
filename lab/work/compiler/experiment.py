"""Measure sparse task synthesis, accepted-task rate, cost, and standalone replay."""

import os

# Limit all numerical kernels before importing NumPy or SciPy.
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import minimize

from bench import EVAL_SEEDS, nmse, primitives, tasks
from compiler import compile_task, donor_values, emit, find_program, fit_donors, powers_upto
from model import infer_program, legendre_basis, load, predict, save


HERE = Path(__file__).resolve().parent
THRESHOLD = 0.01


def ridge(design, y, alpha):
    center = design.mean(axis=0)
    ds = design - center
    # Dual solve keeps the expensive linear system bounded by support size.
    coeff = ds.T @ np.linalg.solve(ds @ ds.T + alpha*np.eye(len(ds)), y - y.mean())
    return coeff, float(y.mean() - (center @ coeff).item())


def linear_model(basis, x, y, alpha, source_weights=0):
    coeff, bias = ridge(basis(x), y, alpha)
    return lambda data: basis(data) @ coeff + bias, len(coeff) + 1 + source_weights


def donor_quadratic(bank, x):
    values = donor_values(bank, x)
    i, j = np.triu_indices(values.shape[1])
    return np.column_stack((values, values[:, i]*values[:, j]))


def randomize_donors(bank):
    rng = np.random.default_rng(9401)
    coeff = bank["donor_weights"].copy()
    degrees = bank["powers"].sum(axis=1)
    for idx in range(coeff.shape[1]):
        for degree in np.unique(degrees):
            mask = degrees == degree
            coeff[mask, idx] = rng.permutation(coeff[mask, idx])
    return {"powers": bank["powers"], "donor_weights": coeff}


def prepare_retrieval(bank, examples):
    records = []
    for task in examples:
        model, (pair, op) = compile_task(bank, task["x"], task["y"])
        records.append((pair, op, model["head"]))
    return records


def fit_retrieval(bank, library, x, y):
    features = donor_values(bank, x)
    candidates = np.column_stack([infer_program(features[:, pair], op, head)
                                  for pair, op, head in library])
    centered = candidates - candidates.mean(axis=0)
    slopes = ((y - y.mean())*centered).sum(axis=0) / (np.square(centered).sum(axis=0) + 1e-9)
    offsets = y.mean() - slopes*candidates.mean(axis=0)
    idx = np.square(candidates*slopes + offsets - y).sum(axis=0).argmin()
    model = emit(bank, *library[idx])
    return lambda data: slopes[idx]*predict(model, data) + offsets[idx], model_size(model) + 2


def direct_mlp(x, y):
    width = 48
    rng = np.random.default_rng(3210)
    initial = np.r_[rng.normal(0, 0.55, (4, width)).ravel(), np.zeros(width),
                    rng.normal(0, 0.15, width), y.mean()]
    y = y[:, 0]

    def forward(params, data):
        h = np.tanh(data @ params[:4*width].reshape(4, width) + params[4*width:5*width])
        return h, h @ params[5*width:6*width] + params[-1]

    def objective(params):
        hidden, pred = forward(params, x)
        residual = (pred - y) / np.sqrt(len(y))
        outgoing = params[5*width:6*width]
        last_grad = 2*residual / np.sqrt(len(y))
        input_grad = (1 - np.square(hidden)) * outgoing * last_grad[:, None]
        grad = np.r_[(x.T @ input_grad).ravel(), input_grad.sum(axis=0), hidden.T @ last_grad,
                     last_grad.sum()]
        scale = 2e-4
        grad[:-1] += 2*scale*params[:-1]
        return residual @ residual + scale*(params[:-1] @ params[:-1]), grad

    result = minimize(objective, initial, jac=True, method="L-BFGS-B", options={"maxiter": 300})
    return lambda data: forward(result.x, data)[1][:, None], result.x.size


def model_size(checkpoint):
    return checkpoint["donor_weights"].size + checkpoint["head"].size


def compiled_model(bank, x, y):
    checkpoint, metadata = compile_task(bank, x, y)
    return (lambda data: predict(checkpoint, data), model_size(checkpoint), checkpoint, metadata)


def supplied_program(bank, task):
    pair = task["pair"]
    op = task["op"]
    checkpoint = emit(bank, pair, op, task["coeff"])
    return lambda data: predict(checkpoint, data), model_size(checkpoint)


def exact_primitive_search(x, y):
    pair, op, head = find_program(primitives(x), y)
    return lambda data: infer_program(primitives(data)[:, pair], op, head), head.size


def report(rows):
    summary = {}
    for method in dict.fromkeys(row["method"] for row in rows):
        selected = [row for row in rows if row["method"] == method]
        errors = np.asarray([row["nmse"] for row in selected])
        summary[method] = {
            "tasks": len(selected), "mean_nmse": float(errors.mean()),
            "median_nmse": float(np.median(errors)), "worst_nmse": float(errors.max()),
            "pass_at_0.01": float(np.mean(errors <= THRESHOLD)),
            "median_compile_ms": float(np.median([row["compile_ms"] for row in selected])),
            "median_predict_1024_ms": float(np.median([row["predict_1024_ms"] for row in selected])),
            "median_weights": float(np.median([row["weights"] for row in selected])),
        }
    return summary


def run(split, seeds, outdir):
    outdir.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    bank = fit_donors(primitives)
    donor_seconds = perf_counter() - start
    start = perf_counter()
    random_bank = randomize_donors(bank)
    random_seconds = perf_counter() - start
    start = perf_counter()
    library = prepare_retrieval(bank, tasks("train", 3010))
    retrieval_seconds = perf_counter() - start
    validation = tasks("validation", 404)
    start = perf_counter()
    choices = [(degree, powers_upto(degree)) for degree in (3, 4, 6)]
    ridge_trials = []
    for degree, powers in choices:
        for alpha in (0.01, 0.3, 3.0):
            basis = lambda x: legendre_basis(x, powers)
            errors = []
            for task in validation:
                execute, _ = linear_model(basis, task["x"], task["y"], alpha)
                errors.append(nmse(execute(task["xt"]), task["yt"]))
            ridge_trials.append((np.mean(errors), degree, alpha))
    _, degree, alpha = min(ridge_trials)
    powers = powers_upto(degree)
    polynomial_seconds = perf_counter() - start
    bank_weights = bank["donor_weights"].size
    stored, best_replay = False, None
    rows = []
    for seed in seeds:
        for task in tasks(split, seed):
            x, y, xt, yt = (task[key] for key in ("x", "y", "xt", "yt"))
            solvers = {
                "compiler": lambda: compiled_model(bank, x, y),
                "shuffled_donor_compiler": lambda: compiled_model(random_bank, x, y),
                "donor_ridge": lambda: linear_model(lambda m: donor_values(bank, m), x, y, 0.03,
                                                   bank_weights),
                "donor_quadratic_ridge": lambda: linear_model(lambda m: donor_quadratic(bank, m),
                                                             x, y, 0.3, bank_weights),
                "retrieval_affine": lambda: fit_retrieval(bank, library, x, y),
                "direct_polynomial_ridge": lambda: linear_model(lambda m: legendre_basis(m, powers),
                                                                x, y, alpha),
                "direct_mlp": lambda: direct_mlp(x, y),
                "callable_donor_search": lambda: exact_primitive_search(x, y),
                "oracle_program": lambda: supplied_program(bank, task),
            }
            for name, solve in solvers.items():
                start = perf_counter()
                result = solve()
                compile_ms = 1000*(perf_counter() - start)
                execute, size = result[:2]
                predicted = execute(xt)
                timings = []
                for _ in range(3):
                    start = perf_counter()
                    execute(xt)
                    timings.append(1000*(perf_counter() - start))
                predict_ms = float(np.median(timings))
                error = nmse(predicted, yt)
                row = {"method": name, "seed": seed, "task": task["id"], "op": task["op"],
                       "pair": str(task["pair"]), "nmse": error, "compile_ms": compile_ms,
                       "predict_1024_ms": predict_ms, "weights": size,
                       "pass": error <= THRESHOLD, "identified": ""}
                if len(result) == 4:
                    row["identified"] = result[-1] == (task["pair"], task["op"])
                rows.append(row)
                if name == "compiler" and not stored and task["op"] == "product":
                    target = outdir / "example_weights.npz"
                    save(target, result[2])
                    reloaded = predict(load(target), xt)
                    np.testing.assert_array_equal(predicted, reloaded)
                    np.save(outdir / "example_inputs.npy", xt)
                    np.save(outdir / "example_targets.npy", yt)
                    best_replay = {"task": task["id"], "nmse": error, "file_bytes": target.stat().st_size,
                                   "weights": size, "max_difference": float(np.max(abs(predicted - reloaded)))}
                    stored = True
        print(f"Completed {split} seed {seed}", flush=True)
    with (outdir / "rows.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    summary = {"split": split, "seeds": seeds, "upfront_seconds": {"donors": donor_seconds,
               "shuffle": random_seconds, "retrieval": retrieval_seconds,
               "polynomial_validation": polynomial_seconds},
               "donor_training_samples": 12**4, "bank_weights": bank["donor_weights"].size,
               "active_bank_weights": int(np.count_nonzero(bank["donor_weights"])),
               "polynomial_ridge_selected": {"degree": degree, "alpha": alpha},
               "example": best_replay, "methods": report(rows)}
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="validation", choices=("test", "validation", "fresh"))
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    seeds = args.seeds or (EVAL_SEEDS if args.split == "test" else (404,))
    if args.split == "fresh" and args.seeds is None:
        parser.error("fresh split requires explicit seeds")
    run(args.split, seeds, args.out or HERE / args.split)
