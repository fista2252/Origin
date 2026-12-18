#!/usr/bin/env python3
"""Independent reproduction of the frozen Experiment 09 paired group bootstrap."""
import argparse, csv, hashlib, json, random, statistics
from collections import defaultdict
from pathlib import Path

SEED = 20261216
REPS = 50_000
EXPECTED_GIT_BLOB = "fe6b45bf3b56f819ba167a3fce6d0dc04f94157d"
EXPECTED_GROUPS = 12
EXPECTED_SEEDS = [40109, 40111]

def run(path):
    raw = Path(path).read_bytes()
    cells = defaultdict(list)
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["family"] == "pair" and row["support"] in {"32", "64"} and row["method"] in {"trained_compiler", "opus_bayes"}:
                cells[(row["support"], row["group"], row["method"])].append((int(row["seed"]), float(row["nmse"])))
    out = {"input_sha256": hashlib.sha256(raw).hexdigest(), "seed": SEED, "replicates": REPS, "conditions": {}}
    for support in ("32", "64"):
        groups = sorted({g for s, g, _ in cells if s == support})
        if len(groups) != EXPECTED_GROUPS:
            raise ValueError(f"{support}: expected {EXPECTED_GROUPS} groups, got {len(groups)}")
        deltas, means = [], {"trained_compiler": [], "opus_bayes": []}
        for group in groups:
            paired = {}
            for method in means:
                rows = sorted(cells[(support, group, method)])
                if len(rows) != 2 or [s for s, _ in rows] != EXPECTED_SEEDS:
                    raise ValueError(f"bad seed coverage: {support}/{group}/{method}: {rows}")
                vals = [v for _, v in rows]
                means[method].extend(vals)
                paired[method] = statistics.mean(vals)
            deltas.append(paired["trained_compiler"] - paired["opus_bayes"])
        rng = random.Random(SEED)
        boot = []
        for _ in range(REPS):
            boot.append(statistics.mean(deltas[rng.randrange(len(deltas))] for _ in deltas))
        boot.sort()
        out["conditions"][support] = {
            "groups": len(groups),
            "rows_per_group_method": 2,
            "mean_nmse": {m: statistics.mean(v) for m, v in means.items()},
            "mean_group_delta": statistics.mean(deltas),
            "median_group_delta": statistics.median(deltas),
            "compiler_lower_groups": sum(d < 0 for d in deltas),
            "percentile_95": [boot[int(.025 * REPS)], boot[int(.975 * REPS)]],
            "ordered_groups": groups,
            "group_deltas": deltas,
        }
    return out

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("csv", nargs="?", default="experiments/09_donor_compiler/results.csv")
    print(json.dumps(run(p.parse_args().csv), indent=2, sort_keys=True))
