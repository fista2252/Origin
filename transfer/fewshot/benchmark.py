"""Run the locked-source, locked-query convolutional weight-reuse benchmark."""

import argparse
import copy
import csv
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

from generate import Features, generate, load_donor, save_model, support_views, warp
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
SEEDS = (1931, 2053, 2399, 3041, 3359, 4091, 4421, 5003, 5521, 6029, 6637, 7121, 7681)
DATA_SHA = "09f66e6debdee2cd2b5ae59e0d6abbb73fc2b0e0185d2e1957e9ebb51e23aa22"
EPOCHS = 100


def inputs(data_path, split_path):
    assert hashlib.sha256(data_path.read_bytes()).hexdigest() == DATA_SHA
    digits = np.loadtxt(data_path, dtype=np.float32, delimiter=",")
    frozen = json.loads(split_path.read_text(encoding="utf-8"))["splits"]["1931"]
    train = np.asarray(frozen["digits_donor_support"])
    blind = np.asarray(frozen["digits_transfer_blind"])
    source_test = np.setdiff1d(np.asarray(frozen["digits_blind"]), blind)
    pool = np.setdiff1d(frozen["digits_support"], np.r_[train, blind])
    labels = digits[:, -1].astype(np.int64)
    groups = [pool[labels[pool] == label] for label in range(5, 10)]
    assert len(train) == 500 and len(source_test) == 401 and len(blind) == 421 and len(pool) == 475
    assert labels[train].max() == labels[source_test].max() == 4
    assert labels[blind].min() == labels[pool].min() == 5
    assert len(set(np.r_[train, source_test, pool, blind])) == len(digits)
    support = {}
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        if seed == 1931:
            draw = np.asarray(frozen["digits_transfer_support"])
        else:
            draw = rng.permutation(np.concatenate([rng.choice(group, 5, replace=False)
                                                   for group in groups]))
        assert np.isin(draw, pool).all()
        support[seed] = {shots: np.asarray([row for row in draw if row in np.concatenate(
            [draw[labels[draw] == label][:shots] for label in range(5, 10)])])
            for shots in (1, 3, 5)}
    return (torch.from_numpy(digits[:, :64].copy()), torch.from_numpy(labels),
            train, source_test, blind, support)


def source_affine(pixels):
    noise = torch.rand((len(pixels), 5), device=pixels.device) * 2 - 1
    angle, shear, scale, tx, ty = noise.T
    angle = angle * math.radians(18)
    scale = 1 + .15 * scale
    c, s = angle.cos() * scale, angle.sin() * scale
    matrices = torch.stack((c, -s + .12 * shear, .24 * tx, s, c, .24 * ty), dim=1)
    return warp(pixels, matrices.reshape(-1, 2, 3))


def train_source(initial, pixels, labels, validation_x, validation_y, device):
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    encoder = copy.deepcopy(initial).to(device)
    readout = nn.Linear(Features.size, 5, device=device)
    optimizer = torch.optim.AdamW([*encoder.parameters(), *readout.parameters()],
                                  lr=.004, weight_decay=.004)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS, eta_min=.0003)
    pixels, labels = pixels.to(device), labels.to(device)
    for _ in range(EPOCHS):
        for index in torch.randperm(len(pixels), device=device).split(100):
            batch = pixels[index]
            augmented = source_affine(batch)
            views = torch.cat((batch, augmented))
            embedding = encoder(views)
            original, transformed = embedding.chunk(2)
            loss = F.cross_entropy(5 * readout(embedding), labels[index].repeat(2))
            loss += .30 * (original - transformed).square().sum(dim=1).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        schedule.step()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    fit_s = perf_counter() - start
    memory = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    encoder, readout = encoder.cpu().eval(), readout.cpu().eval()
    with torch.no_grad():
        source_acc = (readout(encoder(validation_x)).argmax(1) == validation_y).float().mean().item()
    return encoder, {"fit_s": fit_s, "holdout_accuracy": source_acc, "peak_cuda_allocated_bytes": memory}


def sq_dist(left, right):
    return np.maximum((left**2).sum(1)[:, None] + (right**2).sum(1) - 2 * left @ right.T, 0)


def rbf_fit(pixels, labels, use_augmentation):
    support = (support_views(pixels).reshape(-1, len(pixels), 64).mean(dim=0)
               if use_augmentation else pixels).numpy().astype(np.float64) / 16
    target = np.eye(5)[labels.numpy() - 5]
    scale = support.std(0)
    active = scale[scale > 1e-12]
    floor = np.median(active) / 10 if len(active) else 1
    candidates = []
    for normalization in (np.ones(64), np.maximum(scale, floor)):
        adjusted = support / normalization
        dist = sq_dist(adjusted, adjusted)
        positive = dist[dist > 1e-12]
        median = np.median(positive) if len(positive) else 1
        for factor in (.1, .5, 2., 8.):
            gamma = factor / median
            kernel = np.exp(-gamma * dist)
            mean = kernel.mean(axis=0)
            center = kernel - mean[:, None] - mean + mean.mean()
            for alpha in (.0001, .01, .1, 1.):
                projection = np.eye(len(support)) - 1 / len(support)
                inverse = np.linalg.inv(center + alpha * np.eye(len(support)))
                coefficients = inverse @ (target - target.mean(axis=0))
                residual = coefficients / np.diag(projection @ inverse @ projection)[:, None]
                candidates.append((np.mean(residual**2), normalization, adjusted,
                                   gamma, mean, coefficients))
    _, norm, adjusted, gamma, mean, coefficient = min(candidates, key=lambda item: item[0])
    bias = target.mean(axis=0) - mean @ coefficient

    def predict(query):
        query = query.numpy().astype(np.float64) / 16 / norm
        return np.exp(-gamma * sq_dist(query, adjusted)) @ coefficient + bias

    return predict


def aggregate(tasks):
    grouped = {}
    for row in tasks:
        grouped.setdefault(row["shots"], {}).setdefault(row["method"], []).append(row)
    summary = {}
    rng = np.random.default_rng(63919)
    for shots, methods in grouped.items():
        summary[shots] = out = {}
        learned = np.asarray([r["accuracy"] for r in methods["learned_cnn"]])
        for method, rows in methods.items():
            acc = np.asarray([r["accuracy"] for r in rows])
            diff = learned - acc
            draws = rng.choice(diff, (10_000, len(diff))).mean(1)
            out[method] = {
                "mean_accuracy": float(acc.mean()), "sample_sd_accuracy": float(acc.std(ddof=1)),
                "median_build_ms": float(np.median([r["build_ms"] for r in rows])),
                "median_inference_421_ms": float(np.median([r["query_ms"] for r in rows])),
                "learned_minus_control": float(diff.mean()),
                "learned_minus_control_draw_bootstrap_ci95": np.quantile(draws, [.025, .975]).tolist(),
                "control_wins_ties_losses": [int((diff < 0).sum()), int((diff == 0).sum()),
                                             int((diff > 0).sum())],
            }
    return summary


@torch.no_grad()
def evaluate(pixels, labels, blind, support, learned, random):
    rows, tasks = [], []
    blind_x, blind_y = pixels[blind], labels[blind].numpy()
    paths = {"learned_cnn": "digits5to9.pt", "random_cnn": "digits5to9_random.pt"}
    export = {}
    # Compile all models from support only, then score fixed query inputs.
    classifiers = []
    for seed, nested in support.items():
        for shots, indices in nested.items():
            for method in ("learned_cnn", "random_cnn", "raw_rbf", "augmented_raw_rbf"):
                start = perf_counter()
                if method in paths:
                    model = generate(learned if method == "learned_cnn" else random,
                                     pixels[indices], labels[indices])
                    predict = lambda query, model=model: model(query).numpy()
                else:
                    predict = rbf_fit(pixels[indices], labels[indices], method == "augmented_raw_rbf")
                elapsed = (perf_counter() - start) * 1000
                if seed == 1931 and shots == 5 and method in paths:
                    path = ROOT / paths[method]
                    start = perf_counter()
                    save_model(model, path)
                    export[method] = {"file": path.name, "size_bytes": path.stat().st_size,
                                      "serialization_ms": (perf_counter() - start) * 1000}
                classifiers.append((seed, shots, method, predict, elapsed))
    for seed, shots, method, predict, elapsed in classifiers:
        start = perf_counter()
        scores = predict(blind_x)
        query_ms = (perf_counter() - start) * 1000
        assert scores.shape == (len(blind), 5) and np.isfinite(scores).all()
        prediction = scores.argmax(1) + 5
        if seed == 1931 and shots == 5 and method in paths:
            loaded = torch.jit.load(str(ROOT / paths[method]), map_location="cpu")
            reload_scores = loaded(blind_x).numpy()
            np.testing.assert_allclose(reload_scores, scores, rtol=1e-5, atol=1e-6)
            export[method]["reload_max_abs_error"] = float(np.max(np.abs(reload_scores - scores)))
        tasks.append({"seed": seed, "shots": shots, "method": method,
                      "accuracy": float((prediction == blind_y).mean()),
                      "build_ms": elapsed, "query_ms": query_ms})
        rows.extend((seed, shots, method, int(row_id), int(label), int(pred), *logits)
                    for row_id, label, pred, logits in zip(blind, blind_y, prediction, scores))
    return tasks, rows, export


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT.parent / "vision" / "digits.csv.gz")
    parser.add_argument("--splits", type=Path, default=ROOT.parent / "forge" / "benchmarks" / "splits.json")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(1931)
    pixels, labels, train, source_test, blind, support = inputs(args.data, args.splits)
    random = Features().eval()
    learned, source = train_source(random, pixels[train], labels[train],
                                   pixels[source_test], labels[source_test], torch.device(args.device))
    print("source", source, flush=True)
    torch.save(learned.state_dict(), ROOT / "donor.pt")
    torch.save(random.state_dict(), ROOT / "donor_random.pt")
    source["feature_parameters"] = sum(p.numel() for p in learned.parameters())
    source["device"] = torch.cuda.get_device_name() if args.device == "cuda" else "CPU"
    source["epochs"] = EPOCHS
    source["torch"] = torch.__version__
    load_start = perf_counter()
    learned = load_donor(ROOT / "donor.pt")
    source["reload_ms"] = (perf_counter() - load_start) * 1000
    tasks, scores, export = evaluate(pixels, labels, blind, support, learned, random)
    summary = aggregate(tasks)
    print(json.dumps(summary, indent=2), flush=True)
    results = {"protocol": {"donor_ids": train.tolist(), "source_test_ids": source_test.tolist(),
                            "target_test_ids": blind.tolist(),
                            "support_ids": {seed: {shots: ids.tolist() for shots, ids in draw.items()}
                                            for seed, draw in support.items()}},
               "source": source, "summary": summary, "tasks": tasks, "exports": export}
    (ROOT / "metrics.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    with (ROOT / "scores.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["seed", "shots", "method", "row_id", "target", "prediction",
                         *[f"score_{digit}" for digit in range(5, 10)]])
        writer.writerows(scores)


if __name__ == "__main__":
    main()
