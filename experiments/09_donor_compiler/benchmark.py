"""Run the frozen composition benchmark and record all target episodes."""

import argparse
import csv
import hashlib
import itertools
import json
import os
from pathlib import Path
from time import perf_counter

os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OMP_NUM_THREADS"] = "2"

import numpy as np
import torch

import opus_bayes
import opus_pursuit
from compiler import Standalone, candidates, load_banks, predict, responses, save_model, solve
from source import DIM, DONORS, HERE, ParallelMLP, device_sync, train, truths, uniform

SUPPORTS = (32, 64)
TASK_SEEDS = (40109, 40111)
FAMILIES = (("pair", 1553, 2, 12), ("triple", 1559, 3, 12), ("link", 1567, 3, 8))


def episodes(mean, std):
    triples = set()
    for family, split_seed, arity, count in FAMILIES:
        groups = [
            group for group in itertools.combinations(range(DONORS), arity)
            if group not in triples
        ]
        np.random.default_rng(split_seed).shuffle(groups)
        chosen = groups[4:4 + count]
        if family == "triple":
            triples.update(groups[:4 + count])
        for group_number, group in enumerate(chosen):
            for seed in TASK_SEEDS:
                rng = np.random.default_rng([seed, split_seed, *group])
                x = np.concatenate((uniform(rng, 64), uniform(rng, 1_024)))
                z = (truths(x, 1103) - mean[:DONORS]) / std[:DONORS]
                a = z[:, group]
                signed = lambda n, lo, hi: rng.uniform(lo, hi, n) * rng.choice([-1, 1], n)
                affine = a @ signed(arity, 0.30, 0.80)
                if family == "pair":
                    y = affine + signed(1, 0.70, 1.35)[0] * a.prod(1)
                elif family == "triple":
                    cross = np.stack([a[:, i] * a[:, j] for i, j in itertools.combinations(range(3), 2)], 1)
                    y = affine + cross @ signed(3, 0.20, 0.60) + signed(1, 0.50, 0.90)[0] * a.prod(1)
                else:
                    y = np.tanh(rng.uniform(1.0, 2.5) * affine + rng.uniform(-0.5, 0.5)) + 0.15 * affine
                yield {
                    "family": family, "seed": seed, "group": group, "x": x,
                    "y": y + rng.uniform(-0.35, 0.35), "z": z,
                    "export": group_number == 0 and seed == TASK_SEEDS[0],
                }


def dists(a, b):
    return np.maximum((a ** 2).sum(1)[:, None] + (b ** 2).sum(1) - 2 * a @ b.T, 0)


def kernel_fit(z, y, kind):
    mean, std = z.mean(0), np.maximum(z.std(0), 1e-12)
    a = (z - mean) / std
    if kind == "poly":
        kernels = (lambda p, q: (1 + p @ q.T / p.shape[1]) ** 3,)
    else:
        distance = dists(a, a)
        median = max(float(np.median(distance[np.triu_indices(len(z), 1)])), 1e-8)
        kernels = tuple(
            lambda p, q, length=median * factor: np.exp(-dists(p, q) / length)
            for factor in (0.25, 1, 4, 16)
        )
    yc, ym = y - y.mean(), y.mean()
    best = (float("inf"), None, None)
    for kernel in kernels:
        gram = kernel(a, a)
        gram -= gram.mean(0, keepdims=True)
        gram -= gram.mean(1, keepdims=True)
        eig, v = np.linalg.eigh(gram)
        eig = np.maximum(eig, 0)
        for ridge in (1e-5, 1e-3, 1e-2, 1e-1, 1.0):
            inv = 1 / (eig + ridge)
            dual = v @ ((v.T @ yc) * inv)
            residual = dual / np.maximum(v ** 2 @ inv - 1 / (len(z) * ridge), 1e-9)
            score = residual @ residual
            if score < best[0]:
                best = (score, kernel, dual)
    _, kernel, dual = best
    kmean = kernel(a, a).mean(0)
    return lambda q: ym + (kernel((q - mean) / std, a) - kmean) @ dual


def one_donor(z, y):
    n = z.shape[1]
    options = []
    for degree in (1, 3):
        groups = tuple(((index,),) for index in range(n))
        terms = tuple(tuple((index,) * p for p in range(1, degree + 1)) for index in range(n))
        options.append((tuple(t[0] for t in groups), terms))
    return solve(z, y, options)


def ordinary_models(tasks, device):
    """Fit independent support-only dense MLPs in GPU batches to record both accuracy and cost."""
    torch.manual_seed(8803)
    for n in SUPPORTS:
        for start in range(0, len(tasks), 8):
            batch = tasks[start:start + 8]
            x = torch.tensor(np.stack([t["x"][:n] for t in batch]), device=device)
            y = torch.tensor(np.stack([t["y"][:n] for t in batch]), device=device, dtype=torch.float32)
            ym, ss = y.mean(1, keepdim=True), y.std(1, keepdim=True).clamp_min(1e-8)
            y = (y - ym) / ss
            device_sync(device)
            begin = perf_counter()
            model = ParallelMLP(len(batch), width=320).to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
            for step in range(240):
                if step in (150, 210):
                    optimizer.param_groups[0]["lr"] *= 0.3
                optimizer.zero_grad(set_to_none=True)
                (model(x) - y).square().mean().backward()
                optimizer.step()
            device_sync(device)
            elapsed = (perf_counter() - begin) * 1000 / len(batch)
            model, ym, ss = model.cpu(), ym.cpu(), ss.cpu()
            for index, task in enumerate(batch):
                task.setdefault("scratch", {})[n] = (model.scalar(index).eval(), float(ym[index, 0]),
                                                      float(ss[index, 0]), elapsed)
        print(f"support-only MLP completed for n={n}", flush=True)


def timed(fn, repeat=1):
    durations = []
    for _ in range(repeat):
        begin = perf_counter()
        result = fn()
        durations.append((perf_counter() - begin) * 1000)
    return result, float(np.median(durations))


def network_prediction(model, x):
    with torch.inference_mode():
        return model(torch.from_numpy(x)).reshape(-1).numpy().copy()


def nmse(y, prediction):
    return float(np.mean((y - prediction) ** 2) / y.var())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate(location, tasks, banks):
    rows, manifest = [], []
    model_path = location / "models"
    model_path.mkdir(exist_ok=True)
    specs = candidates(DONORS)

    for index, task in enumerate(tasks):
        x, y, group = task["x"], task["y"], task["group"]
        xq, yq = x[64:], y[64:]
        query = {name: timed(lambda: responses(bank, xq), repeat=3) for name, bank in banks.items()}
        for n in SUPPORTS:
            xs, ys = x[:n], y[:n]
            support = {name: timed(lambda: responses(bank, xs)) for name, bank in banks.items()}
            support["exact"] = task["z"][:n], 0.0
            query["exact"] = task["z"][64:], 0.0

            def row(method, prediction, fit_ms, inference_ms, selected=None, params=None,
                    materialize_ms=None, export_ms=None):
                rows.append({
                    "family": task["family"], "seed": task["seed"], "group": "-".join(map(str, group)),
                    "support": n, "method": method, "nmse": nmse(yq, prediction), "fit_ms": fit_ms,
                    "cpu_query_ms": inference_ms, "selected": "" if selected is None else "-".join(map(str, selected)),
                    "exact_group": "" if selected is None else int(tuple(selected) == group),
                    "parameters": "" if params is None else params,
                    "materialize_ms": "" if materialize_ms is None else materialize_ms,
                    "export_ms": "" if export_ms is None else export_ms,
                })

            for name in ("trained", "random", "unrelated", "exact"):
                zs, response_fit = support[name]
                zq, response_query = query[name]
                result, fit_ms = timed(lambda: solve(zs, ys, specs))
                if name != "trained":
                    prediction, ms = timed(lambda: predict(zq, result), repeat=3)
                    row(f"{name}_compiler", prediction, response_fit + fit_ms, response_query + ms, result[0])
                    continue
                model, materialize_ms = timed(lambda: Standalone(banks[name], result).eval())
                prediction, ms = timed(lambda: network_prediction(model, xq), repeat=3)
                np.testing.assert_allclose(prediction, predict(zq, result), atol=1e-4, rtol=1e-4)
                params, export_ms = sum(p.numel() for p in model.parameters()), None
                if task["export"]:
                    label = f"{task['family']}_{n}"
                    model_file, probe_file = model_path / f"{label}.pt", model_path / f"{label}_probe.npz"
                    _, export_ms = timed(lambda: save_model(model, model_file))
                    reloaded = torch.jit.load(str(model_file), map_location="cpu")
                    replay_prediction = network_prediction(reloaded, xq)
                    np.testing.assert_allclose(prediction, replay_prediction, atol=1e-6, rtol=1e-6)
                    np.savez_compressed(probe_file, x=xq, y=yq, prediction=prediction, support_x=xs, support_y=ys)
                    manifest.append({
                        "family": task["family"], "seed": task["seed"], "support": n,
                        "true_group": list(group), "selected_group": list(result[0]),
                        "model": f"models/{model_file.name}", "model_sha256": digest(model_file),
                        "probe": f"models/{probe_file.name}", "probe_sha256": digest(probe_file),
                        "parameters": params, "bytes": model_file.stat().st_size,
                        "reload_max_absolute_difference": float(np.max(abs(replay_prediction - prediction))),
                        "nmse": nmse(yq, prediction),
                    })
                row("trained_compiler", prediction, response_fit + fit_ms, ms, result[0],
                    params, materialize_ms, export_ms)

            zs, response_fit = support["trained"]
            zq, response_query = query["trained"]
            retrieved, fit_ms = timed(lambda: one_donor(zs, ys))
            prediction, ms = timed(lambda: predict(zq, retrieved), repeat=3)
            row("single_donor_retrieval", prediction, response_fit + fit_ms, response_query + ms, retrieved[0])
            for name, train_input, query_input, kind, prior_fit, prior_query in (
                ("raw_rbf", xs.astype(np.float64), xq.astype(np.float64), "rbf", 0, 0),
                ("donor_rbf", zs, zq, "rbf", response_fit, response_query),
                ("donor_cubic_kernel", zs, zq, "poly", response_fit, response_query),
            ):
                fn, fit_ms = timed(lambda: kernel_fit(train_input, ys, kind))
                prediction, ms = timed(lambda: fn(query_input), repeat=3)
                row(name, prediction, prior_fit + fit_ms, prior_query + ms)
            for name, fit in (("opus_bayes", opus_bayes.fit), ("opus_pursuit", opus_pursuit.fit)):
                (b, w, q), fit_ms = timed(lambda: fit(zs, ys))
                selected = tuple(np.flatnonzero((w != 0) | np.any(q != 0, axis=0)).tolist())
                prediction, ms = timed(lambda: b + zq @ w + ((zq @ q) * zq).sum(1), repeat=3)
                row(name, prediction, response_fit + fit_ms, response_query + ms, selected)
            scratch, ym, sy, fit_ms = task["scratch"].pop(n)
            prediction, ms = timed(lambda: ym + sy * network_prediction(scratch, xq), repeat=3)
            row("support_mlp", prediction, fit_ms, ms, params=sum(p.numel() for p in scratch.parameters()))
        if (index + 1) % 8 == 0:
            print(f"scored {index + 1}/{len(tasks)} target draws", flush=True)
    return rows, manifest


def summarize(rows, source):
    views = {}
    for family in ("pair", "triple", "main", "link"):
        for n in SUPPORTS:
            view = {}
            matches = [r for r in rows if r["support"] == n and
                       (r["family"] == family or family == "main" and r["family"] != "link")]
            primary = np.array([r["nmse"] for r in matches if r["method"] == "trained_compiler"])
            for method in sorted({r["method"] for r in matches}):
                subset = [r for r in matches if r["method"] == method]
                error = np.array([r["nmse"] for r in subset])
                item = {
                    "episodes": len(error), "mean_nmse": float(np.mean(error)),
                    "median_nmse": float(np.median(error)), "nmse_below_0_05": int((error < 0.05).sum()),
                    "median_paired_delta_vs_compiler": float(np.median(error - primary)),
                    "compiler_strict_wins": int(np.sum(primary < error)),
                    "median_fit_ms": float(np.median([r["fit_ms"] for r in subset])),
                    "median_cpu_query_ms": float(np.median([r["cpu_query_ms"] for r in subset])),
                }
                for field in ("parameters", "materialize_ms", "export_ms"):
                    values = [r[field] for r in subset if r[field] != ""]
                    if values:
                        item[f"median_{field}"] = float(np.median(values))
                        if field == "parameters":
                            item["min_parameters"], item["max_parameters"] = min(values), max(values)
                if subset[0]["exact_group"] != "":
                    item["exact_group_matches"] = int(sum(r["exact_group"] for r in subset))
                if method == "trained_compiler":
                    build = np.median([r["fit_ms"] + r["materialize_ms"] for r in subset])
                    upfront = 1000 * (source["source_fit_s"] + source["source_prepare_s"])
                    item["conservative_amortized_build_ms"] = {
                        count: float(build + upfront / count) for count in (10, 100, 1000, 10000)
                    }
                    item["median_build_ms"] = float(build)
                view[method] = item
            views[f"{family}_{n}"] = view
    return views


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    location = args.out
    location.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    torch.manual_seed(8057)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not (location / "bank.pt").is_file():
        train(location, device)
    source = json.loads((location / "source_fit.json").read_text())
    banks, mean, std = load_banks(location / "bank.pt")
    tasks = list(episodes(mean, std))
    ordinary_models(tasks, device)
    rows, manifest = evaluate(location, tasks, banks)
    with (location / "results.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (location / "export_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (location / "summary.json").write_text(json.dumps(summarize(rows, source), indent=2) + "\n")
    print(f"Recorded {len(rows)} method-episode rows and verified {len(manifest)} standalone model reloads.")


if __name__ == "__main__":
    main()
