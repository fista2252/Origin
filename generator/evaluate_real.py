"""Freeze and evaluate ORIGIN support-to-model generation on two public datasets."""

import argparse
import hashlib
import importlib
import io
import json
import os
from pathlib import Path
import platform
import time
import zipfile

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np


DATA = Path(__file__).resolve().parent / "benchmarks"
SEEDS = (1931, 8101, 12907)
DIGIT_COLUMNS = tuple(f"f{i:02d}" for i in range(64))
AIRFOIL_COLUMNS = (
    "log10_frequency_hz",
    "attack_angle_degrees",
    "chord_length_m",
    "free_stream_velocity_m_s",
    "log10_displacement_thickness_m",
)
SOURCES = {
    "digits_source.csv.gz": "09f66e6debdee2cd2b5ae59e0d6abbb73fc2b0e0185d2e1957e9ebb51e23aa22",
    "airfoil_source.zip": "5c7767ba53ad827d3f48ba1eb9434117f4892df8f10bc4c99e118a9e8a7ae07c",
}
RIDGE_ALPHAS = (0.00001, 0.0003, 0.01, 0.3, 10, 300)
RBF_GAMMA_FACTORS = (0.1, 0.5, 2, 8)
RBF_ALPHAS = (0.0001, 0.01, 0.1, 1)
MLP_WIDTHS = (64, 128)
MLP_DECAYS = (0.0001, 0.01)
MLP_EPOCHS = {"classification": (40, 100), "regression": (90, 220)}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_data():
    for name, expected in SOURCES.items():
        if digest(DATA / name) != expected:
            raise ValueError(f"{name} does not match the frozen source")
    digits = np.loadtxt(DATA / "digits_source.csv.gz", delimiter=",")
    with zipfile.ZipFile(DATA / "airfoil_source.zip") as source:
        with source.open("airfoil_self_noise.dat") as lines:
            airfoil = np.loadtxt(lines)
    assert digits.shape == (1797, 65)
    assert airfoil.shape == (1503, 6)
    _, groups = np.unique(airfoil[:, 1:4], axis=0, return_inverse=True)
    airfoil[:, [0, 4]] = np.log10(airfoil[:, [0, 4]])
    return digits, airfoil, groups


def digit_splits(digits, seed):
    rng = np.random.default_rng(seed)
    label = digits[:, -1].astype(int)
    by_class = [rng.permutation(np.flatnonzero(label == digit)) for digit in range(10)]
    def stack(values):
        return rng.permutation(np.concatenate(values))

    return {
        "digits_support": stack([indices[:100] for indices in by_class]),
        "digits_train": stack([indices[:80] for indices in by_class]),
        "digits_validation": stack([indices[80:100] for indices in by_class]),
        "digits_blind": stack([indices[100:] for indices in by_class]),
        "digits_donor_support": stack([indices[:100] for indices in by_class[:5]]),
        "digits_parity_support": stack([indices[:90] for indices in by_class]),
        "digits_transfer_support": stack([indices[90:95] for indices in by_class[5:]]),
        "digits_transfer_blind": stack([indices[95:] for indices in by_class[5:]]),
    }


def airfoil_splits(groups, seed):
    ordering = np.random.default_rng(seed).permutation(np.unique(groups))
    assert len(ordering) == 106
    return {
        "airfoil_support": np.flatnonzero(np.isin(groups, ordering[:80])),
        "airfoil_train": np.flatnonzero(np.isin(groups, ordering[:64])),
        "airfoil_validation": np.flatnonzero(np.isin(groups, ordering[64:80])),
        "airfoil_blind": np.flatnonzero(np.isin(groups, ordering[80:])),
    }


def write_dataset(name, data, indices):
    if name.startswith("digits"):
        header = (*DIGIT_COLUMNS, "target")
        columns = data[indices].astype(int)
        if name == "digits_parity_support":
            columns[:, -1] %= 2
        formatter = "%d"
    else:
        header = (*AIRFOIL_COLUMNS, "target")
        columns = data[indices]
        formatter = "%.17g"
    destination = DATA / f"{name}.csv"
    np.savetxt(destination, columns, delimiter=",", header=",".join(header), comments="", fmt=formatter)
    return destination


def prepare():
    digits, airfoil, groups = read_data()
    freeze = {"sources_sha256": SOURCES, "example_seed": SEEDS[0], "splits": {}, "example_csvs_sha256": {}}
    for seed in SEEDS:
        split = digit_splits(digits, seed) | airfoil_splits(groups, seed)
        freeze["splits"][seed] = {name: indices.tolist() for name, indices in split.items()}
        if seed != SEEDS[0]:
            continue
        for name, indices in split.items():
            source = digits if name.startswith("digits") else airfoil
            path = write_dataset(name, source, indices)
            freeze["example_csvs_sha256"][path.name] = digest(path)
            print(f"{path.name}: {len(indices)} rows", flush=True)
    freeze["protocol"] = {
        "ridge_alphas": RIDGE_ALPHAS,
        "rbf_gamma_factors": RBF_GAMMA_FACTORS,
        "rbf_alphas": RBF_ALPHAS,
        "mlp_widths": MLP_WIDTHS,
        "mlp_decays": MLP_DECAYS,
        "mlp_epochs": MLP_EPOCHS,
        "identities": "Zero-based source row indices stored without labels. All methods use the same IDs per task.",
        "airfoil_group": "Attack angle, chord length and free-stream velocity, shared across different frequencies.",
    }
    (DATA / "splits.json").write_text(json.dumps(freeze, separators=(",", ":")) + "\n", encoding="utf-8")


def labels(data, indices, kind, classes):
    y = data[indices, -1]
    if kind == "regression":
        return y[:, None]
    return np.eye(len(classes))[np.searchsorted(classes, y)]


def scores(expected, prediction, kind):
    delta = expected - prediction
    if kind == "classification":
        return {
            "accuracy": float(np.mean(prediction.argmax(axis=1) == expected.argmax(axis=1))),
            "brier": float(np.mean(np.sum(delta**2, axis=1))),
        }
    return {
        "r2": float(1 - np.sum(delta**2) / np.sum((expected - expected.mean(axis=0))**2)),
        "rmse": float(np.sqrt(np.mean(delta**2))),
    }


def validation_loss(expected, prediction, kind):
    result = scores(expected, prediction, kind)
    if kind == "classification":
        return (1 - result["accuracy"], result["brier"])
    return (result["rmse"],)


def standardization(x, use_global=False):
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    if use_global:
        scale = np.full(x.shape[1], np.sqrt(np.mean(std**2)))
    else:
        active = std[std > 1e-12]
        floor = np.median(active) / 10 if len(active) else 1.0
        scale = np.maximum(std, floor)
    return mean, np.where(scale > 1e-12, scale, 1)


def ridge_fit(x, y, alpha):
    from scipy.linalg import solve

    mean, scale = standardization(x)
    z = (x - mean) / scale
    gram = z.T @ z
    gram.flat[::len(gram) + 1] += alpha * len(x)
    coeff = solve(gram, z.T @ (y - y.mean(axis=0)), assume_a="pos")
    weights = {"W0": coeff / scale[:, None], "b0": y.mean(axis=0) - (mean / scale) @ coeff}
    return lambda query: dense_predict(weights, query), weights


def dense_predict(weights, x):
    x = x.astype(weights["W0"].dtype, copy=False)
    for layer in range(len(weights) // 2):
        x = x @ weights[f"W{layer}"] + weights[f"b{layer}"]
        if layer + 1 < len(weights) // 2:
            np.maximum(x, 0, out=x)
    return x


def kernel_fit(x, y, alpha, gamma_factor, use_global):
    from scipy.linalg import solve
    from scipy.spatial.distance import cdist, pdist, squareform

    mean, scale = standardization(x, use_global)
    z = (x - mean) / scale
    distances = pdist(z, metric="sqeuclidean")
    positive = distances[distances > 1e-12]
    gamma = gamma_factor / np.median(positive) if len(positive) else gamma_factor
    k = np.exp(-gamma * squareform(distances))
    k.flat[::len(k) + 1] += alpha
    intercept = y.mean(axis=0)
    coeff = solve(k, y - intercept, assume_a="pos")
    weights = {"centers": z, "mean": mean, "scale": scale, "gamma": np.array(gamma),
               "coeff": coeff, "intercept": intercept}

    def predict(query):
        values = np.exp(-gamma * cdist((query - mean) / scale, z, metric="sqeuclidean"))
        return intercept + values @ coeff

    return predict, weights


def mlp_fit(x, y, kind, seed, width, decay, epochs, val=None):
    import torch
    from torch import nn

    mean, scale = standardization(x)
    if kind == "regression":
        y_mean, y_scale = y.mean(axis=0), np.maximum(y.std(axis=0), 1e-9)
        target = torch.tensor((y - y_mean) / y_scale, dtype=torch.float32)
        criterion = nn.MSELoss()
    else:
        y_mean, y_scale = np.zeros(y.shape[1]), np.ones(y.shape[1])
        target = torch.from_numpy(y.argmax(axis=1))
        criterion = nn.CrossEntropyLoss()

    torch.manual_seed(seed)
    batch_rng = torch.Generator().manual_seed(seed + 1)
    features = torch.tensor((x - mean) / scale, dtype=torch.float32)
    network = nn.Sequential(nn.Linear(x.shape[1], width), nn.ReLU(), nn.Linear(width, width),
                            nn.ReLU(), nn.Linear(width, y.shape[1]))
    optimizer = torch.optim.AdamW(network.parameters(), lr=0.002, weight_decay=decay)
    candidates = []
    for epoch in range(1, max(epochs) + 1):
        for batch in torch.randperm(len(x), generator=batch_rng).split(64):
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(network(features[batch]), target[batch])
            loss.backward()
            optimizer.step()
        if val is not None and epoch in epochs:
            x_val, y_val = val
            with torch.no_grad():
                v = network(torch.tensor((x_val - mean) / scale, dtype=torch.float32)).numpy()
            candidates.append((validation_loss(y_val, v * y_scale + y_mean, kind), epoch))
    if val is not None:
        return min(candidates)

    weights = {}
    for j, layer in enumerate(network[::2]):
        w = layer.weight.detach().numpy().T
        b = layer.bias.detach().numpy()
        if j == 0:
            b = b - (mean / scale) @ w
            w = w / scale[:, None]
        if j == 2:
            w, b = w * y_scale, b * y_scale + y_mean
        weights[f"W{j}"], weights[f"b{j}"] = w.astype(np.float32), b.astype(np.float32)
    return lambda query: dense_predict(weights, query), weights


def size(weights):
    archive = io.BytesIO()
    np.savez_compressed(archive, **weights)
    return {
        "parameters_or_stored_scalars": sum(value.size for value in weights.values()),
        "tensor_bytes": sum(value.nbytes for value in weights.values()),
        "compressed_npz_bytes": archive.tell(),
    }


def milliseconds(start):
    return (time.perf_counter() - start) * 1000


def inference_cost(predict, x):
    times = {}
    for count, iterations in ((1, 45), (128, 15)):
        batch = x[:count]
        predict(batch)
        elapsed = []
        for _ in range(iterations):
            start = time.perf_counter_ns()
            predict(batch)
            elapsed.append(time.perf_counter_ns() - start)
        times[f"inference_{len(batch)}_rows_ms"] = float(np.median(elapsed) / 1_000_000)
    return times


def measured(predict, weights, x_test, y_test, kind, fit_ms, selection_ms, detail, **extras):
    prediction = predict(x_test)
    if not np.isfinite(prediction).all():
        raise ValueError("non-finite test predictions")
    return {
        **scores(y_test, prediction, kind),
        "fit_ms": fit_ms,
        "selection_ms": selection_ms,
        "total_build_ms": fit_ms + selection_ms,
        **inference_cost(predict, x_test),
        **size(weights),
        "fit_detail": detail,
        **extras,
    }


def select_ridge(x, y, xv, yv, kind):
    def candidate(alpha):
        predict, _ = ridge_fit(x, y, alpha)
        return validation_loss(yv, predict(xv), kind)

    return (min(RIDGE_ALPHAS, key=candidate),)


def select_kernel(x, y, xv, yv, kind):
    from scipy.linalg import solve
    from scipy.spatial.distance import cdist, pdist, squareform

    intercept = y.mean(axis=0)
    centered_y = y - intercept
    candidates = []
    for use_global in (False, True):
        mean, scale = standardization(x, use_global)
        z = (x - mean) / scale
        distances = pdist(z, metric="sqeuclidean")
        query_distances = cdist((xv - mean) / scale, z, metric="sqeuclidean")
        positive = distances[distances > 1e-12]
        reference = np.median(positive) if len(positive) else 1.0
        for gamma_factor in RBF_GAMMA_FACTORS:
            gamma = gamma_factor / reference
            query = np.exp(-gamma * query_distances)
            k = np.exp(-gamma * squareform(distances))
            diagonal = np.diag_indices_from(k)
            for alpha in RBF_ALPHAS:
                k[diagonal] = 1 + alpha
                coeff = solve(k, centered_y, assume_a="pos")
                loss = validation_loss(yv, intercept + query @ coeff, kind)
                candidates.append((loss, (alpha, gamma_factor, use_global)))
    return min(candidates)[1]


def select_mlp(x, y, xv, yv, kind, seed):
    candidates = []
    for width in MLP_WIDTHS:
        for decay in MLP_DECAYS:
            loss, epoch = mlp_fit(x, y, kind, seed, width, decay, MLP_EPOCHS[kind], (xv, yv))
            candidates.append((loss, width, decay, epoch))
    _, width, decay, epoch = min(candidates)
    return (width, decay, (epoch,))


def fit_base(method, training, validation, support, blinded, kind, seed):
    x, y = training
    xv, yv = validation
    xs, ys = support
    if method == "Ridge":
        selector, final_fit, extra = select_ridge, ridge_fit, ()
    elif method == "RBF kernel ridge":
        selector, final_fit, extra = select_kernel, kernel_fit, ()
    else:
        selector, final_fit, extra = select_mlp, mlp_fit, (seed,)
    start = time.perf_counter()
    options = selector(x, y, xv, yv, kind, *extra)
    selection_ms = milliseconds(start)
    start = time.perf_counter()
    if method == "PyTorch MLP":
        predict, weights = final_fit(xs, ys, kind, seed, *options)
    else:
        predict, weights = final_fit(xs, ys, *options)
    fit_ms = milliseconds(start)
    return measured(predict, weights, *blinded, kind, fit_ms, selection_ms, options)


def fit_origin(engine, support, blinded, kind, seed):
    start = time.perf_counter()
    weights, info = engine.fit(*support, kind=kind, seed=seed)
    fit_ms = milliseconds(start)
    return measured(lambda query: engine.predict(weights, query), weights, *blinded, kind, fit_ms, 0.0, info)


def split_task(data, split, task):
    kind = "classification" if task == "digits" else "regression"
    classes = np.unique(data[split[f"{task}_support"], -1])
    return tuple(
        (data[split[f"{task}_{part}"], :-1], labels(data, split[f"{task}_{part}"], kind, classes))
        for part in ("train", "validation", "support", "blind")
    )


def transfer(engine, digits, split, seed):
    kind = "classification"
    support_ids = split["digits_transfer_support"]
    test_ids = split["digits_transfer_blind"]
    classes = np.arange(5, 10)
    x, y = digits[support_ids, :-1], labels(digits, support_ids, kind, classes)
    xt, yt = digits[test_ids, :-1], labels(digits, test_ids, kind, classes)
    scratch = fit_origin(engine, (x, y), (xt, yt), kind, seed)
    entries = [{"method": "ORIGIN from scratch", **scratch}]
    check = np.array([np.flatnonzero(y[:, index])[-1] for index in range(y.shape[1])])
    fit = np.setdiff1d(np.arange(len(x)), check)
    baseline = fit_base("RBF kernel ridge", (x[fit], y[fit]), (x[check], y[check]), (x, y), (xt, yt), kind, seed)
    entries.append({"method": "RBF kernel ridge from scratch", **baseline,
                    "n_train": len(fit), "n_validation": len(check)})

    label_end = digits[:, -1].astype(int)
    for task, title, donor_y in (
        ("digits_donor_support", "ORIGIN + disjoint-class digit donor", np.eye(5)[label_end % 5]),
        ("digits_parity_support", "ORIGIN + parity donor", np.eye(2)[label_end % 2]),
    ):
        donor_ids = split[task]
        assert len(np.intersect1d(donor_ids, np.r_[support_ids, test_ids])) == 0
        start = time.perf_counter()
        donor, donor_info = engine.fit(digits[donor_ids, :-1], donor_y[donor_ids], kind=kind, seed=seed)
        donor_ms = milliseconds(start)
        start = time.perf_counter()
        extra = engine.predict(donor, x)
        weights, info = engine.fit(np.column_stack((x, extra)), y, kind=kind, seed=seed)
        fit_ms = milliseconds(start)
        combined = {**weights, **{f"donor_{name}": array for name, array in donor.items()}}

        def predict(raw):
            return engine.predict(weights, np.column_stack((raw, engine.predict(donor, raw))))

        runs = measured(predict, combined, xt, yt, kind, fit_ms, 0.0, info,
                        donor_examples=len(donor_ids), donor_build_ms=donor_ms, donor_fit_detail=donor_info)
        entries.append({"method": title, **runs})

    return [{"task": "digits few-shot reuse", "seed": seed, "kind": kind, "n_support": len(x),
             "n_blind": len(xt), "n_train": None, "n_validation": None, **entry} for entry in entries]


def warmup(engine, baselines):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(32, 5))
    y = (x[:, 0] + x[:, 1] ** 2)[:, None]
    if engine is not None:
        weights, _ = engine.fit(x, y, kind="regression", seed=42)
        engine.predict(weights, x)
    if baselines:
        for fit in (
            lambda: ridge_fit(x, y, 1.0),
            lambda: kernel_fit(x, y, 1.0, 1.0, False),
            lambda: mlp_fit(x, y, "regression", 42, 64, 0.0001, (2,)),
        ):
            predict, _ = fit()
            predict(x)


def evaluate(args):
    digits, airfoil, groups = read_data()
    frozen = json.loads((DATA / "splits.json").read_text(encoding="utf-8"))
    engine_name = "opus_engine" if args.opus_only else "engine"
    module = None if args.baselines_only else importlib.import_module(engine_name)
    competitor = importlib.import_module("opus_engine") if args.paired else None
    baselines = not (args.origin_only or args.opus_only or args.transfer_only or args.paired)
    enabled = None if args.transfer_only else ["Ridge", "RBF kernel ridge", "PyTorch MLP"] if baselines else []
    if args.paired:
        enabled = ["RBF kernel ridge"]
    name = "Claude Opus 5.5 solver" if args.opus_only else "ORIGIN"
    if baselines:
        import torch

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
    warmup(module, baselines)
    if args.paired:
        warmup(competitor, False)
        rng = np.random.default_rng(42)
        x = rng.normal(size=(32, 5))
        predict, _ = kernel_fit(x, x[:, :1], 1.0, 1.0, False)
        predict(x)
    rows = []
    for seed in SEEDS:
        split = digit_splits(digits, seed) | airfoil_splits(groups, seed)
        if {key: ids.tolist() for key, ids in split.items()} != frozen["splits"][str(seed)]:
            raise ValueError(f"seed {seed} does not reproduce the frozen row assignments")
        if enabled is not None:
            for task, data, kind in (("digits", digits, "classification"), ("airfoil", airfoil, "regression")):
                training, validation, support, blinded = split_task(data, split, task)
                detail = {"task": task, "kind": kind, "seed": seed, "n_support": len(support[0]),
                          "n_blind": len(blinded[0]), "n_train": len(training[0]), "n_validation": len(validation[0])}
                if module is not None:
                    entry = fit_origin(module, support, blinded, kind, seed)
                    rows.append({"method": name, **detail, **entry})
                    print(f"{task} {seed} {name} {entry.get('accuracy', entry.get('r2')):.6f} "
                          f"{entry['fit_ms']:.1f} ms", flush=True)
                if competitor is not None:
                    entry = fit_origin(competitor, support, blinded, kind, seed)
                    rows.append({"method": "Claude Opus 5.5 solver", **detail, **entry})
                    print(f"{task} {seed} Claude Opus 5.5 solver {entry.get('accuracy', entry.get('r2')):.6f} "
                          f"{entry['fit_ms']:.1f} ms", flush=True)
                for method in enabled:
                    entry = fit_base(method, training, validation, support, blinded, kind, seed)
                    rows.append({"method": method, **detail, **entry})
                    print(f"{task} {seed} {method} {entry.get('accuracy', entry.get('r2')):.6f} "
                          f"{entry['total_build_ms']:.1f} ms", flush=True)
        if args.transfer_only or (baselines and module is not None):
            new = transfer(module, digits, split, seed)
            rows.extend(new)
            for row in new:
                print(f"{row['task']} {seed} {row['method']} {row['accuracy']:.6f} "
                      f"{row['fit_ms']:.1f} ms", flush=True)

    suffix = ("_paired" if args.paired else "_baselines" if args.baselines_only else "_opus" if args.opus_only else
              "_transfer" if args.transfer_only else "_origin" if args.origin_only else "")
    environment = {"python": platform.python_version(), "host": platform.platform(), "numpy": np.__version__,
                   "blas_threads": 1}
    if module is not None:
        environment["solver_sha256"] = digest(Path(module.__file__))
    if competitor is not None:
        environment["competitor_sha256"] = digest(Path(competitor.__file__))
    if baselines:
        environment["torch"] = torch.__version__
    (DATA / f"metrics{suffix}.json").write_text(
        json.dumps({"environment": environment, "rows": rows}, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true", help="write frozen example CSVs and row IDs")
    phase = parser.add_mutually_exclusive_group()
    phase.add_argument("--baselines-only", action="store_true")
    phase.add_argument("--origin-only", action="store_true")
    phase.add_argument("--transfer-only", action="store_true")
    phase.add_argument("--opus-only", action="store_true")
    phase.add_argument("--paired", action="store_true", help="host both engines and RBF on a single warmed process")
    args = parser.parse_args()
    if args.prepare:
        prepare()
        return
    evaluate(args)


if __name__ == "__main__":
    main()
