#!/usr/bin/env python3
"""Standard-library exact group-level inference audit for Experiment 09."""
import argparse
import csv
import hashlib
import itertools
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

SEEDS = (40109, 40111)
SUPPORTS = ("32", "64")
METHODS = ("trained_compiler", "opus_bayes")
EXPECTED_GROUPS = 12


def exact_sign_flip(deltas):
    n = len(deltas)
    observed = abs(statistics.mean(deltas))
    extreme = 0
    total = 1 << n
    for signs in itertools.product((-1.0, 1.0), repeat=n):
        statistic = abs(sum(s * d for s, d in zip(signs, deltas)) / n)
        if statistic >= observed - 1e-15:
            extreme += 1
    return {"extreme": extreme, "total": total, "p_two_sided": extreme / total}


def exact_sign_test(deltas):
    nonzero = [d for d in deltas if d != 0]
    n = len(nonzero)
    wins = sum(d < 0 for d in nonzero)
    k = min(wins, n - wins)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return {"negative_deltas": wins, "positive_deltas": n - wins,
            "n_nonzero": n, "p_two_sided": min(1.0, 2 * tail)}


def holm_two(p_values):
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    adjusted = [0.0] * len(p_values)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p_values) - rank) * p_values[i])
        adjusted[i] = min(1.0, running)
    return adjusted


def load(path):
    raw = Path(path).read_bytes()
    rows = defaultdict(list)
    with Path(path).open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if (row["family"] == "pair" and row["support"] in SUPPORTS
                    and row["method"] in METHODS):
                key = (row["support"], row["group"], row["method"])
                rows[key].append((int(row["seed"]), float(row["nmse"])))
    output = {"input_path": str(path), "input_sha256": hashlib.sha256(raw).hexdigest(),
              "group_unit": "pair task group", "conditions": {}}
    for support in SUPPORTS:
        groups = sorted({g for s, g, _ in rows if s == support})
        if len(groups) != EXPECTED_GROUPS:
            raise ValueError(f"{support}: expected {EXPECTED_GROUPS} groups, got {len(groups)}")
        deltas = []
        for group in groups:
            means = {}
            for method in METHODS:
                values = sorted(rows[(support, group, method)])
                if [seed for seed, _ in values] != list(SEEDS):
                    raise ValueError(f"invalid seed coverage: {support}/{group}/{method}: {values}")
                means[method] = statistics.mean(v for _, v in values)
            deltas.append(means["trained_compiler"] - means["opus_bayes"])
        loo = [statistics.mean(d for j, d in enumerate(deltas) if j != i)
               for i in range(len(deltas))]
        output["conditions"][support] = {
            "groups": groups, "group_deltas": deltas,
            "mean_group_delta": statistics.mean(deltas),
            "median_group_delta": statistics.median(deltas),
            "trained_compiler_group_wins": sum(d < 0 for d in deltas),
            "exact_sign_flip": exact_sign_flip(deltas),
            "exact_sign_test": exact_sign_test(deltas),
            "leave_one_group_out_mean_range": [min(loo), max(loo)],
        }
    flip_p = [output["conditions"][s]["exact_sign_flip"]["p_two_sided"] for s in SUPPORTS]
    sign_p = [output["conditions"][s]["exact_sign_test"]["p_two_sided"] for s in SUPPORTS]
    for support, adjusted in zip(SUPPORTS, holm_two(flip_p)):
        output["conditions"][support]["holm_sign_flip_p"] = adjusted
    for support, adjusted in zip(SUPPORTS, holm_two(sign_p)):
        output["conditions"][support]["holm_sign_test_p"] = adjusted
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", nargs="?", default="experiments/09_donor_compiler/results.csv")
    parser.add_argument("--expected-git-blob")
    args = parser.parse_args()
    result = load(args.csv)
    if args.expected_git_blob:
        result["expected_git_blob"] = args.expected_git_blob
        result["git_blob_check_note"] = "Git blob SHA is supplied externally; this script independently records SHA-256."
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
