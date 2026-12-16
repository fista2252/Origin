#!/usr/bin/env python3
"""Independent check of group-level medians in the 16 Dec pair audit.

Usage: python verify_pair_audit_medians.py path/to/results.csv
Stdlib only. This verifies row coverage, means, paired group deltas and medians.
It deliberately does not recompute the bootstrap interval.
"""
import csv, json, statistics, sys
from collections import defaultdict

if len(sys.argv) != 2:
    raise SystemExit("usage: verify_pair_audit_medians.py results.csv")
cells = defaultdict(list)
with open(sys.argv[1], newline="", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        if r["family"] == "pair" and r["support"] in {"32", "64"} and r["method"] in {"trained_compiler", "opus_bayes"}:
            cells[(r["support"], r["group"], r["method"])].append((int(r["seed"]), float(r["nmse"])))
out = {}
for support in ("32", "64"):
    groups = sorted({g for s, g, _ in cells if s == support})
    if len(groups) != 12:
        raise SystemExit(f"{support}: expected 12 groups, got {len(groups)}")
    deltas, method_values = [], {"trained_compiler": [], "opus_bayes": []}
    for group in groups:
        paired = {}
        for method in method_values:
            rows = cells[(support, group, method)]
            if len(rows) != 2 or sorted(seed for seed, _ in rows) != [40109, 40111]:
                raise SystemExit(f"bad seed coverage: {support}/{group}/{method}: {rows}")
            vals = [v for _, v in rows]
            method_values[method].extend(vals)
            paired[method] = statistics.mean(vals)
        deltas.append(paired["trained_compiler"] - paired["opus_bayes"])
    out[support] = {
        "groups": len(groups),
        "mean_nmse": {m: statistics.mean(v) for m, v in method_values.items()},
        "mean_group_delta": statistics.mean(deltas),
        "median_group_delta": statistics.median(deltas),
        "groups_compiler_lower": sum(d < 0 for d in deltas),
        "group_deltas": dict(zip(groups, deltas)),
    }
print(json.dumps(out, indent=2, sort_keys=True))
