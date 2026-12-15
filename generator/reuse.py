"""Benchmark target classifiers generated with disjoint-class digit donors."""

import argparse
import csv
import io
import itertools
import json
import os
from pathlib import Path
import platform
import time

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

import engine
from evaluate_real import DATA, digest
import opus_engine
import opus_router
import reuse_engine


DESTINATION = Path(__file__).with_name("reuse_results")
FROZEN_SEED = 1931
RANDOM_SEEDS = (2053, 2399, 3041, 3359, 4091, 4421, 5003, 5521, 6029, 6637, 7121, 7681)
COMPARISONS = {
    "router_donor": ("router_scratch", "router_random_donor", "opus_scratch", "origin", "rbf"),
    "patch_ridge": ("random_patch_ridge", "fourier_patch_ridge", "templates", "rbf"),
    "patch_rbf": ("random_patch_rbf", "fourier_patch_rbf", "rbf"),
    "source_metric_rbf": ("rbf", "templates", "origin"),
}


def milliseconds(start):
    return (time.perf_counter_ns() - start) / 1_000_000


def measure(function, *args, **kwargs):
    start = time.perf_counter_ns()
    result = function(*args, **kwargs)
    return result, milliseconds(start)


def one_hot(labels, first):
    return np.eye(5)[labels.astype(int) - first]


def inputs():
    frozen = json.loads((DATA / "splits.json").read_text(encoding="utf-8"))
    source_path = DATA / "digits_source.csv.gz"
    assert digest(source_path) == frozen["sources_sha256"][source_path.name]
    digits = np.loadtxt(source_path, delimiter=",")
    split = frozen["splits"][str(FROZEN_SEED)]
    donor_ids = np.asarray(split["digits_donor_support"])
    test_ids = np.asarray(split["digits_transfer_blind"])
    initial_ids = np.asarray(split["digits_transfer_support"])
    pool_ids = np.setdiff1d(split["digits_support"], np.r_[test_ids, donor_ids])
    assert len(np.intersect1d(donor_ids, test_ids)) == len(np.intersect1d(initial_ids, test_ids)) == 0
    assert np.isin(initial_ids, pool_ids).all()
    assert len(donor_ids) == 500 and len(pool_ids) == 475
    groups = [pool_ids[digits[pool_ids, -1] == label] for label in range(5, 10)]
    draws = [(FROZEN_SEED, initial_ids)]
    for seed in RANDOM_SEEDS:
        rng = np.random.default_rng(seed)
        draws.append((seed, rng.permutation(np.concatenate([rng.choice(group, 5, replace=False)
                                                           for group in groups]))))
    return digits, donor_ids, test_ids, draws, split


def randomize_donor(donor, xd):
    """Keep donor width, column magnitudes, and each source activation quantile."""
    rng = np.random.default_rng(FROZEN_SEED)
    source_w, source_b = donor["W0"], donor["b0"]
    directions = rng.standard_normal(source_w.T.shape)
    w = (directions / np.linalg.norm(directions, axis=1, keepdims=True)).T
    w *= np.linalg.norm(source_w, axis=0)
    quantiles = np.sum(xd @ source_w + source_b <= 0, axis=0)
    ranked = np.sort(xd @ w, axis=0)
    lo = np.maximum(quantiles - 1, 0)
    hi = np.minimum(quantiles, len(xd) - 1)
    columns = np.arange(w.shape[1])
    b = -(ranked[lo, columns] + ranked[hi, columns]) / 2.0
    return {"W0": w, "b0": b}


def rbf_fit(x, y):
    raw = x / 16.0
    scale = raw.std(axis=0)
    floor = np.median(scale[scale > 1e-12]) / 10.0
    scales = (np.ones(raw.shape[1]), np.maximum(scale, floor))
    candidates = []
    for current in scales:
        weights, detail = reuse_engine._head(raw / current, y, use_rbf=True)
        candidates.append(({"scale": current, **weights}, detail))
    weights, detail = min(candidates, key=lambda item: item[1]["loo_loss"])
    return weights, {**detail, "per_pixel_scale": bool(np.any(weights["scale"] != 1))}


def template_fit(x, y):
    centers = y.T @ (x / 16.0) / y.sum(axis=0)[:, None]
    head = 2 * centers.T
    offset = -np.sum(centers**2, axis=1)
    return {"head": head, "offset": offset}, {"rule": "nearest raw-pixel class mean"}


def inference_ms(predict, x, count):
    samples = [measure(predict, x[:count])[1] for _ in range(20)]
    return float(np.median(samples))


def describe(weights):
    archive = io.BytesIO()
    np.savez_compressed(archive, **weights)
    return {"scalars": sum(arr.size for arr in weights.values()), "tensor_bytes": sum(
        arr.nbytes for arr in weights.values()), "npz_bytes": archive.tell()}


def assess(method, runtime, fitted, build_ms, prep_ms, xt, yt, seed, export):
    weights, detail = fitted
    predict = lambda x: runtime.predict(weights, x)
    scores = predict(xt)
    assert scores.shape == (len(xt), 5) and np.isfinite(scores).all()
    predictions = scores.argmax(axis=1)
    if export:
        path = DESTINATION / f"{method}.npz"
        np.savez_compressed(path, **weights)
        with np.load(path, allow_pickle=False) as archive:
            reloaded = runtime.predict(dict(archive), xt)
        np.testing.assert_allclose(reloaded, scores, rtol=1e-12, atol=1e-12)
    return dict(
        method=method, seed=seed, accuracy=float(np.mean(predictions == yt.argmax(axis=1))),
        squared_score_error=float(np.mean(np.sum((scores - yt)**2, axis=1))),
        warm_build_ms=build_ms, cold_build_ms=build_ms + prep_ms, donor_prep_ms=prep_ms,
        inference_1_ms=inference_ms(predict, xt, 1), inference_128_ms=inference_ms(predict, xt, 128),
        standalone_predictor=runtime.__name__, reloaded=export,
        **describe(weights), detail=detail,
    ), predictions + 5


def summarize(rows, comparisons=COMPARISONS):
    by_method = {}
    for row in rows:
        by_method.setdefault(row["method"], []).append(row)
    summary = {}
    for name, group in by_method.items():
        summary[name] = {"accuracy": float(np.mean([r["accuracy"] for r in group]))}
        for value in ("warm_build_ms", "cold_build_ms", "inference_1_ms", "inference_128_ms",
                      "scalars", "tensor_bytes", "npz_bytes"):
            summary[name][f"median_{value}"] = float(np.median([r[value] for r in group]))
    rng = np.random.default_rng(314159)
    paired = {}
    for target, references in comparisons.items():
        for reference in references:
            values = np.array([t["accuracy"] - r["accuracy"]
                               for t, r in zip(by_method[target], by_method[reference], strict=True)])
            bootstrap = rng.choice(values, size=(5000, len(values))).mean(axis=1)
            paired[f"{target} vs {reference}"] = {
                "accuracy_delta": float(values.mean()),
                "draw_bootstrap_95pct": np.quantile(bootstrap, (0.025, 0.975)).tolist(),
                "wins_ties_losses": [int(np.sum(values > 0)), int(np.sum(values == 0)), int(np.sum(values < 0))],
                "draw_accuracy_deltas": values.tolist(),
            }
    return summary, paired


def main():
    DESTINATION.mkdir(exist_ok=True)
    (digits, donor_ids, test_ids, draws, frozen), data_ms = measure(inputs)
    xd, yd = digits[donor_ids, :-1], one_hot(digits[donor_ids, -1], 0)
    xt = digits[test_ids, :-1]
    (donor, donor_detail), donor_ms = measure(opus_engine.fit, xd, yd, "classification", FROZEN_SEED)
    random_donor, randomize_ms = measure(randomize_donor, donor, xd)
    prepared = {mode: measure(reuse_engine.prepare, xd, yd, mode)
                for mode in ("patch", "random", "fourier", "source_metric")}
    novel_source_ids = np.asarray(frozen["digits_blind"])
    novel_source_ids = novel_source_ids[digits[novel_source_ids, -1] < 5]
    source_prediction = opus_engine.predict(donor, digits[novel_source_ids, :-1]).argmax(axis=1)
    source_accuracy = float(np.mean(source_prediction == digits[novel_source_ids, -1]))

    np.savez_compressed(DESTINATION / "opus_source_donor.npz", **donor)
    compiled, traces = [], {}
    # Compile every representation before reading the blind target labels.
    for seed, support_ids in draws:
        x, y = digits[support_ids, :-1], one_hot(digits[support_ids, -1], 5)
        cases = [
            ("router_donor", opus_router, donor_ms, measure(opus_router.fit_transfer, x, y, [donor], seed=seed)),
            ("router_scratch", opus_router, 0, measure(opus_router.fit_transfer, x, y, [], seed=seed)),
            ("router_random_donor", opus_router, donor_ms + randomize_ms,
             measure(opus_router.fit_transfer, x, y, [random_donor], seed=seed)),
            ("opus_scratch", opus_engine, 0, measure(opus_engine.fit, x, y, "classification", seed)),
            ("origin", engine, 0, measure(engine.fit, x, y, "classification", seed)),
            ("rbf", reuse_engine, 0, measure(rbf_fit, x, y)),
            ("templates", reuse_engine, 0, measure(template_fit, x, y)),
        ]
        for mode, (weights, prep_ms) in prepared.items():
            display = {"patch": "patch", "random": "random_patch", "fourier": "fourier_patch",
                       "source_metric": "source_metric"}[mode]
            kernels = (True,) if mode == "source_metric" else (False, True)
            for use_rbf in kernels:
                name = f"{display}_{'rbf' if use_rbf else 'ridge'}"
                cases.append((name, reuse_engine, prep_ms, measure(reuse_engine.fit, weights, x, y, use_rbf)))
        compiled.append((seed, cases))

    yt = one_hot(digits[test_ids, -1], 5)
    rows = []
    for seed, cases in compiled:
        traces[seed] = {"label": yt.argmax(axis=1) + 5}
        for name, runtime, prep_ms, (fitted, build_ms) in cases:
            metrics, predicted = assess(name, runtime, fitted, build_ms, prep_ms, xt, yt, seed,
                                        export=seed == FROZEN_SEED)
            rows.append(metrics)
            traces[seed][name] = predicted
    summary, paired = summarize(rows)
    result = {
        "environment": {"platform": platform.platform(), "python": platform.python_version(),
                        "numpy": np.__version__, "threads": 1},
        "protocol": {"source_classes": list(range(5)), "target_classes": list(range(5, 10)),
                     "frozen_split_seed": FROZEN_SEED, "random_sampling_seeds": RANDOM_SEEDS,
                     "donor_ids": donor_ids.tolist(), "blind_ids": test_ids.tolist(),
                     "support_ids": {seed: ids.tolist() for seed, ids in draws},
                     "fixed_blind_reuse": True},
        "data_load_and_split_ms": data_ms,
        "opus_source_fit": {**donor_detail, **describe(donor), "fit_ms": donor_ms,
                            "accuracy": source_accuracy, "n_source_blind": len(novel_source_ids)},
        "summary": summary, "paired": paired, "runs": rows,
    }
    (DESTINATION / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    with (DESTINATION / "predictions.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(("draw", "source_row_id", *traces[FROZEN_SEED]))
        for seed, predictions in traces.items():
            writer.writerows((seed, *row) for row in zip(test_ids, *predictions.values()))
    for method, result in sorted(summary.items(), key=lambda item: -item[1]["accuracy"]):
        print(f"{method:23s} {result['accuracy']:.4f} | {result['median_warm_build_ms']:.2f} ms warm | "
              f"{result['median_cold_build_ms']:.2f} ms cold | {result['median_npz_bytes']:.0f} bytes")


def choose_donor_weight(x, y, ratios, control):
    """Select a residual channel weight entirely within digits 0–4."""
    fourier = reuse_engine.prepare(x, y, "fourier")
    labels = y.argmax(axis=1)
    correct = np.zeros(len(ratios), dtype=int)
    for pair in itertools.combinations(range(5), 2):
        is_target = np.isin(labels, pair)
        source_y = y[~is_target][:, [label for label in range(5) if label not in pair]]
        donor, _ = opus_engine.fit(x[~is_target], source_y, "classification", FROZEN_SEED)
        if control:
            donor = randomize_donor(donor, x[~is_target])
        bank = reuse_engine.prepare_shifted_donor(fourier, donor, x[~is_target])
        rng = np.random.default_rng(FROZEN_SEED)
        groups = [np.flatnonzero(labels == label) for label in pair]
        for _ in range(2):
            support = np.concatenate([rng.choice(group, 5, replace=False) for group in groups])
            validation = np.setdiff1d(np.concatenate(groups), support)
            sy = np.eye(2)[(labels[support] == pair[1]).astype(int)]
            for i, ratio in enumerate(ratios):
                weighted_bank = ({**bank, "donor_scale": bank["donor_scale"] * ratio}
                                 if ratio else fourier)
                w, _ = reuse_engine.fit(weighted_bank, x[support], sy, use_rbf=True)
                pred = reuse_engine.predict(w, x[validation]).argmax(axis=1)
                correct[i] += np.sum(pred == (labels[validation] == pair[1]))
    best = int(np.argmax(correct))
    return ratios[best], correct.tolist()


def followup():
    """Score pooled shifted donor features on new fixed blind rows."""
    DESTINATION.mkdir(exist_ok=True)
    digits, donor_ids, previous_blind, previous_draws, frozen = inputs()
    previously_seen = np.unique(np.concatenate([previous_blind, *[ids for _, ids in previous_draws]]))
    target_pool = np.unique(np.concatenate([ids for _, ids in previous_draws]))
    new_blind = np.setdiff1d(frozen["digits_support"], np.r_[previously_seen, donor_ids])
    groups = [target_pool[digits[target_pool, -1] == label] for label in range(5, 10)]
    x_source = digits[donor_ids, :-1]
    y_source = one_hot(digits[donor_ids, -1], 0)
    ratios = (0.0, 0.25, 0.50, 0.75, 1.0, 1.5, 2.0)
    (ratio, source_scores), selection_ms = measure(choose_donor_weight, x_source, y_source, ratios, False)
    (ratio_random, random_source_scores), random_selection_ms = measure(
        choose_donor_weight, x_source, y_source, ratios, True)
    fourier, fourier_ms = measure(reuse_engine.prepare, x_source, y_source, "fourier")
    real_bank, real_ms = fourier, fourier_ms
    random_bank, random_ms = fourier, fourier_ms
    if ratio or ratio_random:
        (donor, _), donor_ms = measure(opus_engine.fit, x_source, y_source, "classification", FROZEN_SEED)
        if ratio:
            real_bank, real_ms = measure(reuse_engine.prepare_shifted_donor, fourier, donor, x_source)
            real_ms += donor_ms + fourier_ms
        random_donor, randomize_ms = measure(randomize_donor, donor, x_source)
        random_bank, random_ms = measure(reuse_engine.prepare_shifted_donor, fourier, random_donor, x_source)
        random_ms += donor_ms + randomize_ms + fourier_ms
    fixed = [
        ("followup_fourier", fourier_ms, fourier),
        ("followup_donor", real_ms,
         {**real_bank, "donor_scale": real_bank["donor_scale"] * ratio} if ratio else fourier),
        ("followup_random", random_ms if ratio_random else fourier_ms,
         {**random_bank, "donor_scale": random_bank["donor_scale"] * ratio_random} if ratio_random else fourier),
        ("followup_random_matched", random_ms if ratio else fourier_ms,
         {**random_bank, "donor_scale": random_bank["donor_scale"] * ratio} if ratio else fourier),
    ]
    compiled = {}
    support_draws = {}
    for seed in RANDOM_SEEDS:
        rng = np.random.default_rng(seed + 10000)
        indices = rng.permutation(np.concatenate([rng.choice(group, 5, replace=False) for group in groups]))
        support_draws[seed] = indices.tolist()
        x, y = digits[indices, :-1], one_hot(digits[indices, -1], 5)
        compiled[seed] = [(name, prep, measure(reuse_engine.fit, bank, x, y, use_rbf=True))
                          for name, prep, bank in fixed]
        compiled[seed].append(("followup_rbf", 0, measure(rbf_fit, x, y)))

    xt, yt = digits[new_blind, :-1], one_hot(digits[new_blind, -1], 5)
    rows, traces = [], {}
    for seed, cases in compiled.items():
        traces[seed] = {"label": yt.argmax(axis=1) + 5}
        for name, prep, (fitted, build_ms) in cases:
            metrics, predicted = assess(name, reuse_engine, fitted, build_ms, prep, xt, yt, seed,
                                        export=seed == RANDOM_SEEDS[0])
            rows.append(metrics)
            traces[seed][name] = predicted
    comparisons = {"followup_donor": ("followup_fourier", "followup_random", "followup_random_matched",
                                      "followup_rbf")}
    summary, paired = summarize(rows, comparisons)
    result = {
        "ratios": ratios, "source_only_correct_donor": source_scores, "source_only_correct_random": random_source_scores,
        "chosen_donor_ratio": ratio, "chosen_random_ratio": ratio_random,
        "one_time_donor_recipe_selection_ms": selection_ms, "one_time_random_recipe_selection_ms": random_selection_ms,
        "blind_ids": new_blind.tolist(), "support_ids": support_draws, "excluded_primary_ids": previously_seen.tolist(),
        "summary": summary, "paired": paired, "runs": rows,
    }
    (DESTINATION / "followup.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    with (DESTINATION / "followup_predictions.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(("draw", "source_row_id", *traces[RANDOM_SEEDS[0]]))
        for seed, predictions in traces.items():
            writer.writerows((seed, *row) for row in zip(new_blind, *predictions.values()))
    print("Fresh blind rows", len(new_blind), "source-selected weights", ratio, ratio_random, flush=True)
    for method, result in sorted(summary.items(), key=lambda item: -item[1]["accuracy"]):
        print(f"{method:24s} {result['accuracy']:.4f} | {result['median_warm_build_ms']:.2f} ms warm | "
              f"{result['median_cold_build_ms']:.2f} ms cold | {result['median_npz_bytes']:.0f} bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--followup", action="store_true", help="run the fresh-blind shifted donor experiment")
    args = parser.parse_args()
    followup() if args.followup else main()
