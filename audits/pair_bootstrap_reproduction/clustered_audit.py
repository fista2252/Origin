#!/usr/bin/env python3
"""Reproduce the paired target-group bootstrap in PROTOCOL.md (stdlib only)."""
import argparse, csv, json, random, statistics
from collections import defaultdict
from pathlib import Path

SEED = 20261216
REPS = 50_000

def audit(path):
    cells = defaultdict(list)
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["family"] != "pair" or row["support"] not in {"32", "64"}:
                continue
            if row["method"] not in {"trained_compiler", "opus_bayes"}:
                continue
            key = (row["support"], row["group"], row["method"])
            cells[key].append((int(row["seed"]), float(row["nmse"])))
    output = {}
    for support in ("32", "64"):
        groups = sorted({g for s, g, m in cells if s == support})
        if len(groups) != 12:
            raise ValueError(f"expected 12 groups at support={support}; got {len(groups)}")
        deltas, means = [], {}
        for method in ("trained_compiler", "opus_bayes"):
            vals = []
            for group in groups:
                rows = cells[(support, group, method)]
                if len(rows) != 2 or sorted(seed for seed, _ in rows) != [40109, 40111]:
                    raise ValueError(f"invalid seed coverage: {support}/{group}/{method}: {rows}")
                vals.extend(v for _, v in rows)
            means[method] = statistics.mean(vals)
        for group in groups:
            a = cells[(support, group, "trained_compiler")]
            b = cells[(support, group, "opus_bayes")]
            if {s for s, _ in a} != {s for s, _ in b}:
                raise ValueError(f"unpaired task seeds in {support}/{group}")
            deltas.append(statistics.mean(v for _, v in a) - statistics.mean(v for _, v in b))
        rng = random.Random(SEED)
        boot = []
        for _ in range(REPS):
            boot.append(statistics.mean(deltas[rng.randrange(len(deltas))] for _ in deltas))
        boot.sort()
        output[support] = {
            "groups": len(groups), "task_seeds_per_group": 2,
            "mean_nmse": means,
            "mean_group_paired_delta_compiler_minus_bayes": statistics.mean(deltas),
            "median_group_delta": statistics.median(deltas),
            "groups_compiler_lower_nmse": sum(d < 0 for d in deltas),
            "bootstrap_replicates": REPS, "bootstrap_seed": SEED,
            "cluster_bootstrap_percentile_95": [boot[int(.025 * REPS)], boot[int(.975 * REPS)]],
            "group_deltas": dict(zip(groups, deltas)),
        }
    return output

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="?", default=None)
    args = ap.parse_args()
    csv_path = Path(args.csv) if args.csv else Path(__file__).resolve().parents[2] / "experiments" / "09_donor_compiler" / "results.csv"
    print(json.dumps(audit(csv_path), indent=2, sort_keys=True))
}
