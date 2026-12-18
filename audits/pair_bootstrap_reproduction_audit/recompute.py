#!/usr/bin/env python3
"""Recompute Experiment 09 pair-vs-Opus-Bayes group bootstrap from raw CSV.

Stdlib only. Run from repository root:
  python audits/pair_bootstrap_reproduction_audit/recompute.py
"""
import argparse
import csv
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path

SEED = 20261216
REPS = 50_000
METHODS = ("trained_compiler", "opus_bayes")
TASK_SEEDS = (40109, 40111)


def analyze(csv_path):
    cells = defaultdict(list)
    total_rows = 0
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            total_rows += 1
            if row["family"] != "pair" or row["support"] not in {"32", "64"}:
                continue
            if row["method"] not in METHODS:
                continue
            cells[(row["support"], row["group"], row["method"])].append(
                (int(row["seed"]), float(row["nmse"]))
            )

    output = {"source_rows": total_rows, "seed": SEED, "replicates": REPS}
    for support in ("32", "64"):
        groups = sorted({g for s, g, m in cells if s == support})
        if len(groups) != 12:
            raise ValueError(f"{support}: expected 12 groups, found {len(groups)}")
        deltas = []
        method_values = {m: [] for m in METHODS}
        for group in groups:
            means = {}
            for method in METHODS:
                rows = sorted(cells[(support, group, method)])
                if tuple(seed for seed, _ in rows) != TASK_SEEDS:
                    raise ValueError(
                        f"{support}/{group}/{method}: expected seeds {TASK_SEEDS}, got {rows}"
                    )
                vals = [value for _, value in rows]
                method_values[method].extend(vals)
                means[method] = statistics.mean(vals)
            deltas.append(means["trained_compiler"] - means["opus_bayes"])

        rng = random.Random(SEED)
        boot = []
        for _ in range(REPS):
            boot.append(statistics.mean(deltas[rng.randrange(len(deltas))]
                                        for _ in deltas))
        boot.sort()
        output[support] = {
            "groups": len(groups),
            "method_mean_nmse": {m: statistics.mean(v) for m, v in method_values.items()},
            "mean_group_delta": statistics.mean(deltas),
            "median_group_delta": statistics.median(deltas),
            "compiler_lower_groups": sum(d < 0 for d in deltas),
            "group_deltas": dict(zip(groups, deltas)),
            "bootstrap_percentile_95": [
                boot[int(0.025 * REPS)], boot[int(0.975 * REPS)]
            ],
        }
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "csv", nargs="?",
        default="experiments/09_donor_compiler/results.csv"
    )
    args = parser.parse_args()
    print(json.dumps(analyze(Path(args.csv)), indent=2, sort_keys=True))
