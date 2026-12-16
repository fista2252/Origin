"""Leave-one-group-out sensitivity audit for Experiment 09 pair tasks."""
import argparse, csv, json
from pathlib import Path

GROUPS = ["1-10", "1-7", "1-9", "10-11", "2-7", "3-6", "4-11", "4-5", "6-10", "7-9", "8-9", "9-11"]
SEEDS = [40109, 40111]
SUPPORTS = [32, 64]
SOURCE_CSV_BLOB_SHA = "fe6b45bf3b56f819ba167a3fce6d0dc04f94157d"


def analyze(path):
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 1408:
        raise ValueError(f"expected 1408 rows, found {len(rows)}")
    indexed = {}
    for row in rows:
        if row["family"] == "pair" and row["method"] in ("trained_compiler", "opus_bayes"):
            key = (row["group"], int(row["seed"]), int(row["support"]), row["method"])
            indexed[key] = float(row["nmse"])
    result = {"source_csv_blob_sha": SOURCE_CSV_BLOB_SHA, "rows": len(rows), "conditions": {}}
    for support in SUPPORTS:
        group_deltas = []
        for group in GROUPS:
            paired = []
            for seed in SEEDS:
                c = indexed[(group, seed, support, "trained_compiler")]
                b = indexed[(group, seed, support, "opus_bayes")]
                paired.append(c - b)
            group_deltas.append({"group": group, "mean_delta": sum(paired) / len(paired),
                                 "seed_deltas": paired})
        full = sum(x["mean_delta"] for x in group_deltas) / len(group_deltas)
        loo = []
        for item in group_deltas:
            estimate = (len(GROUPS) * full - item["mean_delta"]) / (len(GROUPS) - 1)
            loo.append({"omitted_group": item["group"], "mean_delta": estimate})
        result["conditions"][str(support)] = {
            "delta_definition": "trained_compiler NMSE minus Opus Bayesian NMSE; negative favors compiler",
            "full_mean_group_delta": full,
            "group_deltas": group_deltas,
            "loo": loo,
            "loo_min": min(x["mean_delta"] for x in loo),
            "loo_max": max(x["mean_delta"] for x in loo),
            "all_loo_same_sign": all(x["mean_delta"] < 0 for x in loo) or all(x["mean_delta"] > 0 for x in loo),
        }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=Path(__file__).parents[2] / "experiments/09_donor_compiler/results.csv")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    rendered = json.dumps(analyze(args.csv), indent=2, sort_keys=True) + "\n"
    if args.out:
        args.out.write_text(rendered, encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
