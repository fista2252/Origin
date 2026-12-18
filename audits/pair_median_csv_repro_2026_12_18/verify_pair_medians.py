#!/usr/bin/env python3
"""Recompute corrected paired-group medians from the frozen donor compiler CSV.

Usage: python verify_pair_medians.py path/to/results.csv
Standard library only. Does not compute bootstrap intervals.
"""
import csv, statistics, sys
from collections import defaultdict

if len(sys.argv) != 2:
    raise SystemExit("usage: python verify_pair_medians.py results.csv")
cells = defaultdict(list)
with open(sys.argv[1], newline="", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        if row["family"] == "pair" and row["support"] in {"32", "64"} and row["method"] in {"trained_compiler", "opus_bayes"}:
            cells[(row["support"], row["group"], row["method"])].append((int(row["seed"]), float(row["nmse"])))

for support in ("32", "64"):
    groups = sorted({g for s, g, _ in cells if s == support})
    if len(groups) != 12:
        raise SystemExit(f"{support}: expected 12 groups, got {len(groups)}")
    deltas = []
    vals = {"trained_compiler": [], "opus_bayes": []}
    for group in groups:
        means = {}
        for method in vals:
            rows = cells[(support, group, method)]
            if len(rows) != 2 or sorted(seed for seed, _ in rows) != [40109, 40111]:
                raise SystemExit(f"bad seed coverage: {support}/{group}/{method}: {rows}")
            values = [v for _, v in rows]
            vals[method].extend(values)
            means[method] = statistics.mean(values)
        deltas.append(means["trained_compiler"] - means["opus_bayes"])
    print({
        "support": support,
        "groups": len(groups),
        "mean_trained_compiler_nmse": statistics.mean(vals["trained_compiler"]),
        "mean_opus_bayes_nmse": statistics.mean(vals["opus_bayes"]),
        "mean_group_delta": statistics.mean(deltas),
        "median_group_delta": statistics.median(deltas),
        "groups_compiler_lower": sum(d < 0 for d in deltas),
    })
